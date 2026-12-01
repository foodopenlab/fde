"""평가 v2 데이터 준비: policy.pdf에서 랜덤 100쪽 → Docling 파싱 → 두 가지 청킹 → RAG 인덱스

1) 랜덤 100쪽 (seed 42) → 부분 PDF로 Docling 변환 (parse_36_45.py와 같은 설정: CPU, OCR 없음)
   → eval2/md/pNNN.md (원본 쪽 번호)
2) 문제 생성용 청크 (RAG에는 쓰지 않음): 마크다운 헤딩 구조의 리프 섹션 단위 → eval2/qgen_chunks.jsonl
3) RAG용 청크 (베이스라인과 같은 방식): 조 단위로 자른 뒤 200자 / 40 겹침 → eval2/rag_chunks.jsonl
   → Chroma eval2/chroma_db, 컬렉션 policy_eval2 (e5-small, passage: 접두어, 코사인)

실행: ./venv/bin/python eval2_prepare.py            (파싱 포함 전체)
      ./venv/bin/python eval2_prepare.py --skip-parse  (md가 이미 있으면 청킹·인덱싱만)
"""
import argparse
import html
import json
import random
import re
import time
from pathlib import Path

import pymupdf

from chunk_compare import (SECTION_LINE_RE, clause_spans, fixed_chunks, section_at_page_start,
                           section_spans, strip_section_lines, toc_sections, value_at)

BASE = Path(__file__).parent
PDF_PATH = BASE / "data" / "policy.pdf"
OUT = BASE / "eval2"
MD_DIR = OUT / "md"
SEED = 42
N_PAGES = 100
QGEN_MIN_CHARS = 80  # 리프 섹션 본문이 이보다 짧으면 문제 생성 후보에서 뺀다
COLLECTION = "policy_eval2"
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)


def sample_pages():
    n = pymupdf.open(PDF_PATH).page_count
    return sorted(random.Random(SEED).sample(range(1, n + 1), N_PAGES))


def parse(pages):
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # 선택한 쪽만 담은 부분 PDF를 만들어 한 번에 변환 (부분 PDF i쪽 = 원본 pages[i-1]쪽)
    src = pymupdf.open(PDF_PATH)
    src.select([p - 1 for p in pages])
    sub_path = OUT / "subset.pdf"
    src.save(sub_path)

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    t0 = time.perf_counter()
    doc = conv.convert(str(sub_path)).document
    print(f"변환 {time.perf_counter() - t0:.1f}s ({len(pages)}쪽)")
    MD_DIR.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(pages, 1):
        (MD_DIR / f"p{p:03d}.md").write_text(doc.export_to_markdown(page_no=i), encoding="utf-8")


def load_pages(pages):
    return {p: html.unescape((MD_DIR / f"p{p:03d}.md").read_text(encoding="utf-8")).strip() for p in pages}


def page_contexts(pages, texts, sections):
    """각 쪽 첫머리의 (이어받는 조, 관). 바로 앞 쪽이 샘플에 없으면 이어받을 조를 모른다 → ''."""
    ctx, carry, prev = {}, "", None
    for p in pages:
        if prev != p - 1:
            carry = ""
        text = texts[p]
        ctx[p] = (carry, section_at_page_start(sections, p))
        cs = clause_spans(text, carry)
        carry = cs[-1][1]
        sec_lines = list(SECTION_LINE_RE.finditer(text))
        if sec_lines and (len(cs) == 1 or sec_lines[-1].start() > cs[-1][0]):
            carry = ""
        prev = p
    return ctx


# ---------- 문제 생성용: 리프 섹션 ----------

def leaf_sections(text):
    """헤딩 블록 중 다음 헤딩이 더 깊지 않은 블록 = 리프. 첫 헤딩 앞 본문(앞 쪽에서 이어진 내용)도 리프로 본다.
    반환 [(heading_path, heading, body)]"""
    hs = list(HEADING_RE.finditer(text))
    out = []
    if not hs or hs[0].start() > 0:
        body = text[: hs[0].start() if hs else len(text)].strip()
        if body:
            out.append(([], "", body))
    stack = []  # [(level, title)]
    for i, m in enumerate(hs):
        lvl, title = len(m.group(1)), m.group(2).strip()
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        stack.append((lvl, title))
        nxt = hs[i + 1] if i + 1 < len(hs) else None
        if nxt and len(nxt.group(1)) > lvl:
            continue  # 자식 헤딩이 있으면 리프가 아님
        body = text[m.end(): nxt.start() if nxt else len(text)].strip()
        out.append(([t for _, t in stack[:-1]], title, body))
    return out


def build_qgen_chunks(pages, texts, ctx):
    rows = []
    for p in pages:
        carry = ctx[p][0]
        for n, (path, heading, body) in enumerate(leaf_sections(texts[p]), 1):
            rows.append({
                "chunk_id": f"q{p:03d}_{n:02d}", "page": p,
                "heading": heading or (f"(이어짐) {carry}" if carry else "(이어짐)"),
                "heading_path": path, "text": body, "chars": len(body),
                "eligible": len(body) >= QGEN_MIN_CHARS,
            })
    return rows


# ---------- RAG용: 베이스라인 (조 단위 → 200/40) ----------

def build_rag_chunks(pages, texts, sections, ctx):
    rows = []
    for p in pages:
        text = texts[p]
        carry, start_sec = ctx[p]
        cspans = clause_spans(text, carry)
        sspans = section_spans(text, start_sec, sections)
        bounds = sorted({0, *[o for o, _ in cspans[1:]], *[m.start() for m in SECTION_LINE_RE.finditer(text)]})
        n = 0
        for i, s in enumerate(bounds):
            e = bounds[i + 1] if i + 1 < len(bounds) else len(text)
            body = strip_section_lines(text[s:e]).strip()
            if not body:
                continue
            for a, b in fixed_chunks(body):
                n += 1
                rows.append({"chunk_id": f"p{p:03d}_{n:03d}", "text": body[a:b], "page": p,
                             "section": value_at(sspans, s), "clause": value_at(cspans, s)})
    return rows


def index(rows, collection=COLLECTION):
    import chromadb
    import search
    db = chromadb.PersistentClient(path=str(OUT / "chroma_db"))
    if collection in [c.name for c in db.list_collections()]:
        db.delete_collection(collection)
    col = db.create_collection(collection, configuration={"hnsw": {"space": "cosine"}},
                               metadata={"embedding_model": search.EMBED_MODEL})
    for i in range(0, len(rows), 500):
        part = rows[i:i + 500]
        col.add(ids=[r["chunk_id"] for r in part], documents=[r["text"] for r in part],
                embeddings=search.embed_passages([r["text"] for r in part]),
                metadatas=[{"page": r["page"], "section": r["section"], "clause": r["clause"]} for r in part])
    print(f"인덱스: {OUT / 'chroma_db'} 컬렉션 {collection} {col.count()}개")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-parse", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    pages = sample_pages()
    (OUT / "pages.json").write_text(json.dumps({"seed": SEED, "pages": pages}), encoding="utf-8")
    print(f"샘플 {len(pages)}쪽: {pages}")
    if not args.skip_parse:
        parse(pages)

    texts = load_pages(pages)
    sections = toc_sections(pymupdf.open(PDF_PATH))
    ctx = page_contexts(pages, texts, sections)

    q = build_qgen_chunks(pages, texts, ctx)
    write_jsonl(OUT / "qgen_chunks.jsonl", q)
    print(f"문제 생성용 리프 섹션 {len(q)}개 (≥{QGEN_MIN_CHARS}자 {sum(r['eligible'] for r in q)}개)")

    r = build_rag_chunks(pages, texts, sections, ctx)
    write_jsonl(OUT / "rag_chunks.jsonl", r)
    print(f"RAG 청크 {len(r)}개 (clause 빈 값 {sum(not x['clause'] for x in r)}개)")
    index(r)


if __name__ == "__main__":
    main()
