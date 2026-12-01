"""청킹 방식 비교 (policy.pdf 36~45쪽, Docling 파싱 결과 md/p036.md~p045.md 사용)

1) p038.md를 3가지 방식으로 청킹 → chunk_compare.html
   - 고정 길이: 200자 / 40자 겹침
   - 재귀 분할: RecursiveCharacterTextSplitter 200자 / 40자 겹침
   - 문서 구조: 줄 맨 앞 '제n조'(Markdown 헤딩 '#' 허용)에서 자르기
2) 36~45쪽 전체: 조 단위로 자른 뒤 조 안에서 고정 길이(200/40) → chunks.jsonl

메타데이터는 LLM 없이 규칙으로만 붙인다.
- page    : 청크가 속한 원본 PDF 쪽
- section : PDF 목차(TOC)의 '제n관' + 페이지 안의 '제n관' 헤딩 줄로 전환 지점 판정
- clause  : 정규식으로 찾은 조 헤딩(번호+제목). 페이지 첫머리가 앞 쪽 조의 연속이면 이어받음.
            알 수 없으면 빈 문자열.
- chars   : 글자 수

전처리: Docling이 이스케이프한 HTML 엔티티(&lt;부표5&gt; 등)를 html.unescape로 되돌린다.

실행: ./venv/bin/python chunk_compare.py   (먼저 parse_36_45.py로 md/ 생성)
"""

import base64
import html
import json
import re
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE = Path(__file__).parent
PDF_PATH = BASE / "data" / "policy.pdf"
MD_DIR = BASE / "md"
OUT_HTML = BASE / "chunk_compare.html"
OUT_JSONL = BASE / "chunks.jsonl"

FIRST, LAST = 36, 45
TARGET_PAGE = 38
SIZE, OVERLAP = 200, 40
IMG_DPI = 110

# 줄 맨 앞(헤딩 '#' 허용)의 '제n조' 또는 '제n조의m' + 공백 + 제목
CLAUSE_RE = re.compile(r"^(?:#+\s*)?(제\d+조(?:의\d+)?)\s+(.+?)\s*$", re.M)
# 줄 맨 앞의 '제n관' 헤딩 줄
SECTION_LINE_RE = re.compile(r"^(?:#+\s*)?(제\d+관)\s+(.+?)\s*$", re.M)


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


# ---------- 입력 ----------

def load_pages():
    pages = {}
    for p in range(FIRST, LAST + 1):
        raw = (MD_DIR / f"p{p:03d}.md").read_text(encoding="utf-8")
        pages[p] = html.unescape(raw).strip()
    return pages


def toc_sections(doc):
    """PDF 목차에서 '제n관' 항목만 [(시작쪽, 제목)]"""
    return [(pg, norm(t)) for _lvl, t, pg in doc.get_toc() if re.match(r"제\d+관", t)]


def section_at_page_start(sections, p):
    """p쪽 첫머리의 관 = 시작쪽이 p보다 앞인 마지막 관 (p쪽에서 시작하는 관은 헤딩 줄에서 전환)"""
    cur = ""
    for pg, title in sections:
        if pg < p:
            cur = title
    return cur


# ---------- 메타데이터 ----------

def clause_spans(text, carry):
    """[(시작 offset, clause)] — offset 0은 앞 쪽에서 이어받은 조(carry)"""
    spans = [(0, carry)]
    for m in CLAUSE_RE.finditer(text):
        spans.append((m.start(), f"{m.group(1)} {norm(m.group(2))}"))
    return spans


def section_spans(text, start_section, sections):
    titles = {t.split()[0]: t for _, t in sections}  # '제2관' -> '제2관 보험금의 지급'
    spans = [(0, start_section)]
    for m in SECTION_LINE_RE.finditer(text):
        spans.append((m.start(), titles.get(m.group(1), f"{m.group(1)} {norm(m.group(2))}")))
    return spans


def value_at(spans, pos):
    v = ""
    for off, val in spans:
        if off <= pos:
            v = val
    return v


def values_in(spans, start, end):
    """[start, end) 구간에 걸친 값들(순서 유지, 중복 제거)"""
    out = [value_at(spans, start)]
    for off, val in spans:
        if start < off < end and val not in out:
            out.append(val)
    return [v for v in out if v]


def meta(text, start, end, page, cspans, sspans):
    return {
        "page": page,
        "section": value_at(sspans, start),
        "clause": value_at(cspans, start),
        "spans": values_in(cspans, start, end),  # HTML 표시용: 청크가 걸친 조들
        "chars": end - start,
    }


# ---------- 청킹 ----------

def fixed_chunks(text, size=SIZE, overlap=OVERLAP):
    """[(start, end)] 글자 단위 고정 길이"""
    out, step = [], size - overlap
    for s in range(0, len(text), step):
        e = min(s + size, len(text))
        out.append((s, e))
        if e == len(text):
            break
    return out


def recursive_chunks(text):
    sp = RecursiveCharacterTextSplitter(chunk_size=SIZE, chunk_overlap=OVERLAP, add_start_index=True)
    out = []
    for d in sp.create_documents([text]):
        s = d.metadata["start_index"]
        out.append((s, s + len(d.page_content)))
    return out


def structure_chunks(text):
    """줄 맨 앞 '제n조'에서 자르기. 첫 헤딩 앞부분(앞 쪽 조의 연속)도 하나의 청크."""
    cuts = sorted({0, *[m.start() for m in CLAUSE_RE.finditer(text)]})
    out = []
    for i, s in enumerate(cuts):
        e = cuts[i + 1] if i + 1 < len(cuts) else len(text)
        seg = text[s:e]
        e2 = s + len(seg.rstrip())
        if text[s:e2].strip():
            out.append((s, e2))
    return out


METHODS = [
    ("fixed", "고정 길이 (200자 / 40 겹침)", fixed_chunks),
    ("recursive", "재귀 분할 RecursiveCharacterTextSplitter (200 / 40)", recursive_chunks),
    ("structure", "문서 구조 (줄 맨 앞 '제n조')", structure_chunks),
]


# ---------- 페이지별 문맥(이어받는 조·관) ----------

def page_contexts(pages, sections):
    """각 쪽의 (첫머리 clause, 첫머리 section). 앞 쪽 마지막 조를 이어받는다. 36쪽 앞은 모름 → ''."""
    ctx, carry = {}, ""
    for p in range(FIRST, LAST + 1):
        text = pages[p]
        start_sec = section_at_page_start(sections, p)
        ctx[p] = (carry, start_sec)
        cs = clause_spans(text, carry)
        carry = cs[-1][1]
        # 새 관이 시작되면 이전 관의 조는 끝난 것으로 본다 (헤딩 없이 관 경계를 넘는 조는 없음)
        sec_lines = list(SECTION_LINE_RE.finditer(text))
        if sec_lines and (len(cs) == 1 or sec_lines[-1].start() > cs[-1][0]):
            carry = ""
    return ctx


def strip_section_lines(text):
    """관 헤딩 줄은 section 메타데이터로만 쓰고 청크 본문에서는 뺀다 (chunks.jsonl용)"""
    return SECTION_LINE_RE.sub("", text)


# ---------- 4) chunks.jsonl ----------

def build_jsonl(pages, sections, ctx):
    rows = []
    for p in range(FIRST, LAST + 1):
        text = pages[p]
        carry, start_sec = ctx[p]
        cspans = clause_spans(text, carry)
        sspans = section_spans(text, start_sec, sections)
        # 경계: 조 헤딩 + 관 헤딩 줄
        bounds = sorted({0, *[o for o, _ in cspans[1:]], *[m.start() for m in SECTION_LINE_RE.finditer(text)]})
        n = 0
        for i, s in enumerate(bounds):
            e = bounds[i + 1] if i + 1 < len(bounds) else len(text)
            clause = value_at(cspans, s)
            section = value_at(sspans, s)
            body = strip_section_lines(text[s:e]).strip()
            if not body:
                continue
            for a, b in fixed_chunks(body):
                n += 1
                rows.append({
                    "chunk_id": f"p{p:03d}_{n:03d}",
                    "text": body[a:b],
                    "page": p,
                    "section": section,
                    "clause": clause,
                })
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


# ---------- 메인 ----------

def main():
    doc = pymupdf.open(PDF_PATH)
    sections = toc_sections(doc)
    pages = load_pages()
    ctx = page_contexts(pages, sections)

    # 1~3) p038 비교
    text = pages[TARGET_PAGE]
    carry, start_sec = ctx[TARGET_PAGE]
    cspans = clause_spans(text, carry)
    sspans = section_spans(text, start_sec, sections)
    methods = []
    for key, label, fn in METHODS:
        chunks = []
        for s, e in fn(text):
            chunks.append({"text": text[s:e], **meta(text, s, e, TARGET_PAGE, cspans, sspans)})
        lens = [c["chars"] for c in chunks]
        methods.append({
            "key": key, "label": label, "chunks": chunks,
            "stats": {"count": len(chunks), "avg": round(sum(lens) / len(lens), 1),
                      "min": min(lens), "max": max(lens),
                      "multi_clause": sum(len(c["spans"]) > 1 for c in chunks)},
        })
        print(f"[{key}] {len(chunks)}개, 평균 {sum(lens)/len(lens):.1f}자")

    img = base64.b64encode(doc[TARGET_PAGE - 1].get_pixmap(dpi=IMG_DPI).tobytes("png")).decode()
    data = {"page": TARGET_PAGE, "image": img, "md": text, "methods": methods,
            "carry": carry, "section": start_sec}
    OUT_HTML.write_text(HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")),
                        encoding="utf-8")
    print(f"저장: {OUT_HTML}")

    # 4) 전체
    rows = build_jsonl(pages, sections, ctx)
    empty = sum(1 for r in rows if not r["clause"])
    print(f"저장: {OUT_JSONL}  {len(rows)}개 청크 (clause 빈 값 {empty}개)")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>청킹 방식 비교 — policy.pdf p.38</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e1dc;--acc:#2f5bd3;--warn:#b0601a;--ov:rgba(47,91,211,.14)}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#ecebe6;--mute:#9a9992;--line:#34332f;--acc:#7f9cff;--warn:#e39a55;--ov:rgba(127,156,255,.2)}}
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 -apple-system,"Apple SD Gothic Neo",system-ui,sans-serif;background:var(--bg);color:var(--ink);height:100vh;display:flex;flex-direction:column}
header{display:flex;gap:24px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
h1{font-size:15px;margin:0}
.sub{font-size:12px;color:var(--mute)}
table.sum{border-collapse:collapse;font-size:12px;margin-left:auto}
table.sum th,table.sum td{padding:2px 10px;text-align:right;font-variant-numeric:tabular-nums;border-bottom:1px solid var(--line)}
table.sum th:first-child,table.sum td:first-child{text-align:left}
main{flex:1;display:grid;grid-template-columns:1.1fr 1fr 1fr 1fr;min-height:0}
.col{display:flex;flex-direction:column;min-height:0;border-right:1px solid var(--line)}
.col:last-child{border-right:0}
.col h2{margin:0;padding:8px 12px;font-size:13px;border-bottom:1px solid var(--line);background:var(--panel);display:flex;justify-content:space-between;gap:6px;align-items:center}
.col h2 .meta{font-weight:400;color:var(--mute);font-size:12px;font-variant-numeric:tabular-nums}
.body{flex:1;overflow:auto;padding:10px}
.tabs button{font:inherit;font-size:12px;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:2px 8px;cursor:pointer}
.tabs button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.src img{width:100%;border:1px solid var(--line);background:#fff}
pre{white-space:pre-wrap;word-break:break-word;font:12px/1.55 ui-monospace,Menlo,monospace;margin:0}
.chunk{background:var(--panel);border:1px solid var(--line);border-radius:8px;margin-bottom:8px;overflow:hidden}
.chunk .m{display:flex;flex-wrap:wrap;gap:4px;padding:6px 8px;border-bottom:1px solid var(--line);font-size:11px}
.tag{padding:1px 6px;border-radius:4px;background:var(--bg);border:1px solid var(--line);font-variant-numeric:tabular-nums}
.tag.id{font-weight:600}
.tag.clause{border-color:var(--acc)}
.tag.multi{color:var(--warn);border-color:var(--warn)}
.tag.none{color:var(--mute);font-style:italic}
.chunk pre{padding:8px}
.ov{background:var(--ov);border-radius:2px}
.legend{font-size:11px;color:var(--mute);padding:6px 10px;border-top:1px solid var(--line);background:var(--panel)}
</style></head><body>
<header>
  <div><h1>청킹 방식 비교 — policy.pdf <span id="pg"></span>쪽</h1>
  <div class="sub">Docling(CPU·OCR 없음) 파싱 → 규칙 기반 메타데이터 (LLM 미사용)</div></div>
  <table class="sum" id="sum"></table>
</header>
<main id="main"></main>
<div class="legend"><span class="ov">파란 배경</span> = 이전 청크와 겹치는 부분 · <span style="color:var(--warn)">⚠ 걸침</span> = 청크가 2개 이상의 조에 걸침 (clause는 청크 시작 위치 기준)</div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
$('pg').textContent = D.page;

let sh = '<tr><th>방식</th><th>청크 수</th><th>평균 길이</th><th>최소</th><th>최대</th><th>조 걸침</th></tr>';
for (const m of D.methods){ const s=m.stats;
  sh += `<tr><td>${esc(m.label)}</td><td>${s.count}</td><td>${s.avg}</td><td>${s.min}</td><td>${s.max}</td><td>${s.multi_clause}</td></tr>`; }
$('sum').innerHTML = sh;

function chunkHTML(c, i, prevEndText){
  // 이전 청크 꼬리와 겹치는 앞부분 강조
  let ov = 0;
  if (prevEndText){ for (let k=Math.min(prevEndText.length,c.text.length); k>0; k--){ if (prevEndText.endsWith(c.text.slice(0,k))){ ov=k; break; } } }
  const body = (ov ? `<span class="ov">${esc(c.text.slice(0,ov))}</span>` : '') + esc(c.text.slice(ov));
  const clause = c.clause ? `<span class="tag clause">${esc(c.clause)}</span>` : '<span class="tag none">clause 없음</span>';
  const multi = c.spans.length>1 ? `<span class="tag multi" title="${esc(c.spans.join(' → '))}">⚠ ${c.spans.length}개 조 걸침</span>` : '';
  return `<div class="chunk"><div class="m"><span class="tag id">#${i+1}</span><span class="tag">p.${c.page}</span><span class="tag">${c.chars}자</span>${ov?`<span class="tag">겹침 ${ov}</span>`:''}<span class="tag">${esc(c.section||'section 없음')}</span>${clause}${multi}</div><pre>${body}</pre></div>`;
}

let h = `<div class="col"><h2>원문 ${D.page}쪽 <span class="tabs"><button id="tImg" class="on">PDF</button> <button id="tMd">Markdown</button></span></h2>
  <div class="body src"><div class="sub" style="margin-bottom:6px">첫머리 관: ${esc(D.section)} · 이어받은 조: ${esc(D.carry||'없음')}</div><div id="srcBody"></div></div></div>`;
for (const m of D.methods){
  let prev = '';
  const cards = m.chunks.map((c,i)=>{ const x = chunkHTML(c,i,prev); prev=c.text; return x; }).join('');
  h += `<div class="col"><h2>${esc(m.label)}<span class="meta">${m.stats.count}개 · 평균 ${m.stats.avg}자</span></h2><div class="body">${cards}</div></div>`;
}
$('main').innerHTML = h;
const showSrc = md => { $('srcBody').innerHTML = md ? `<pre>${esc(D.md)}</pre>` : `<img alt="원본 PDF ${D.page}쪽" src="data:image/png;base64,${D.image}">`;
  $('tImg').classList.toggle('on',!md); $('tMd').classList.toggle('on',md); };
$('tImg').onclick=()=>showSrc(false); $('tMd').onclick=()=>showSrc(true); showSrc(false);
</script></body></html>
"""

if __name__ == "__main__":
    main()
