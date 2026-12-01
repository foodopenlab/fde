"""평가 v2 RAG 인덱스 — 항 단위 청킹 (베이스라인 200자 고정 청킹의 대안)

같은 100쪽(eval2/md)을 다음 경계로 자른다:
  조 헤딩 · 관 헤딩 · 그 밖의 마크다운 헤딩 · 항 표기(줄 맨 앞 '- ①'~'⑳')
- 한 항은 다음 항 표기나 헤딩 전까지다. Docling이 항을 여러 '- ' 줄로 쪼개 놓아도 하나로 묶인다.
  항 아래 '1. 2.' 호도 그 항에 포함된다.
- 500자를 넘는 단위(긴 항, 표, 본문)는 RecursiveCharacterTextSplitter(500/50)로 줄 경계에서 나눈다.
- 40자 미만 조각은 같은 조의 다음 조각 앞에 붙인다.
- 메타데이터(page/section/clause)는 베이스라인과 같은 규칙. 본문 앞에 조 제목을 붙이지 않는다 (청킹 단위만 비교).
→ eval2/rag_chunks_hang.jsonl + Chroma eval2/chroma_db 컬렉션 policy_eval2_hang

실행: ./venv/bin/python eval2_chunk_hang.py
"""
import json
import re

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from chunk_compare import SECTION_LINE_RE, clause_spans, section_spans, strip_section_lines, toc_sections, value_at
from eval2_prepare import HEADING_RE, OUT, PDF_PATH, index, load_pages, page_contexts, write_jsonl

COLLECTION = "policy_eval2_hang"
MAX_CHARS, OVERLAP, MIN_CHARS = 500, 50, 40
HANG_RE = re.compile(r"^(?:-\s*)?[①-⑳]", re.M)
splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_CHARS, chunk_overlap=OVERLAP)


def units(text, cspans):
    """[(start, body)] 경계마다 자른 단위 (관 헤딩 줄은 본문에서 뺀다)"""
    bounds = sorted({0, *[o for o, _ in cspans[1:]], *[m.start() for m in SECTION_LINE_RE.finditer(text)],
                     *[m.start() for m in HEADING_RE.finditer(text)], *[m.start() for m in HANG_RE.finditer(text)]})
    out = []
    for i, s in enumerate(bounds):
        e = bounds[i + 1] if i + 1 < len(bounds) else len(text)
        body = strip_section_lines(text[s:e]).strip()
        if body:
            out.append((s, body))
    return out


def build(pages, texts, sections, ctx):
    rows = []
    for p in pages:
        text = texts[p]
        carry, start_sec = ctx[p]
        cspans = clause_spans(text, carry)
        sspans = section_spans(text, start_sec, sections)
        pending, n = "", 0
        for s, body in units(text, cspans):
            clause = value_at(cspans, s)
            if pending and pending[1] == clause:
                body = pending[0] + "\n" + body
            elif pending:  # 다른 조로 넘어가면 짧은 조각을 단독으로 남긴다
                n += 1
                rows.append({"chunk_id": f"h{p:03d}_{n:03d}", "text": pending[0], "page": p,
                             "section": pending[2], "clause": pending[1]})
            pending = ""
            if len(body) < MIN_CHARS:
                pending = (body, clause, value_at(sspans, s))
                continue
            for part in (splitter.split_text(body) if len(body) > MAX_CHARS else [body]):
                n += 1
                rows.append({"chunk_id": f"h{p:03d}_{n:03d}", "text": part, "page": p,
                             "section": value_at(sspans, s), "clause": clause})
        if pending:
            n += 1
            rows.append({"chunk_id": f"h{p:03d}_{n:03d}", "text": pending[0], "page": p,
                         "section": pending[2], "clause": pending[1]})
    return rows


def main():
    pages = json.loads((OUT / "pages.json").read_text())["pages"]
    texts = load_pages(pages)
    sections = toc_sections(pymupdf.open(PDF_PATH))
    ctx = page_contexts(pages, texts, sections)
    rows = build(pages, texts, sections, ctx)
    write_jsonl(OUT / "rag_chunks_hang.jsonl", rows)
    lens = sorted(len(r["text"]) for r in rows)
    print(f"항 단위 청크 {len(rows)}개 · 길이 중앙값 {lens[len(lens)//2]} · 최대 {lens[-1]} · 40자 미만 {sum(l < 40 for l in lens)}")
    index(rows, COLLECTION)


if __name__ == "__main__":
    main()
