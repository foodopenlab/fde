"""PDF 파서 비교: pymupdf4llm vs Docling vs MarkItDown

- policy.pdf에서 seed 고정 랜덤 페이지 10개(38·78쪽 포함)를 골라
  각 페이지를 1쪽짜리 PDF로 떼어낸 뒤 파서 3개로 Markdown 변환한다.
- CPU only, OCR/VLM 없음 (Docling 기본 파이프라인 + do_ocr=False, pymupdf4llm use_ocr=False)
- 결과는 pdf_parser_compare.html 하나로 저장 (페이지 이미지는 base64 내장)

실행: ./venv/bin/python pdf_parser_compare.py
"""

import base64
import json
import random
import tempfile
import time
import urllib.request
from pathlib import Path

import pymupdf

PDF_URL = "https://rag-contest.asmr-cove.workers.dev/files/policy.pdf"
BASE = Path(__file__).parent
PDF_PATH = BASE / "data" / "policy.pdf"
OUT_HTML = BASE / "pdf_parser_compare.html"

SEED = 42
N_PAGES = 10
MUST_PAGES = [38, 78]  # 1-based
IMG_DPI = 110


def ensure_pdf():
    if not PDF_PATH.exists():
        PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"다운로드: {PDF_URL}")
        urllib.request.urlretrieve(PDF_URL, PDF_PATH)


def pick_pages(total):
    rng = random.Random(SEED)
    pool = [p for p in range(1, total + 1) if p not in MUST_PAGES]
    picked = rng.sample(pool, N_PAGES - len(MUST_PAGES))
    return sorted(MUST_PAGES + picked)


def split_pages(doc, pages, tmpdir):
    """각 페이지를 1쪽짜리 PDF로 저장 → 모든 파서가 동일한 입력을 받는다."""
    paths = {}
    for p in pages:
        one = pymupdf.open()
        one.insert_pdf(doc, from_page=p - 1, to_page=p - 1)
        path = Path(tmpdir) / f"page_{p:03d}.pdf"
        one.save(path)
        one.close()
        paths[p] = path
    return paths


def render_page(doc, p):
    pix = doc[p - 1].get_pixmap(dpi=IMG_DPI)
    return base64.b64encode(pix.tobytes("png")).decode()


# ---------- 파서 ----------

def make_pymupdf4llm():
    import pymupdf4llm

    def run(path):
        return pymupdf4llm.to_markdown(str(path), use_ocr=False, force_ocr=False)

    return run


def make_docling():
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()  # 기본(standard) 파이프라인: layout + table structure
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    def run(path):
        return conv.convert(str(path)).document.export_to_markdown()

    return run


def make_markitdown():
    from markitdown import MarkItDown

    md = MarkItDown(enable_plugins=False)

    def run(path):
        return md.convert(str(path)).text_content

    return run


PARSERS = [
    ("pymupdf4llm", make_pymupdf4llm),
    ("Docling", make_docling),
    ("MarkItDown", make_markitdown),
]


def main():
    ensure_pdf()
    doc = pymupdf.open(PDF_PATH)
    pages = pick_pages(doc.page_count)
    print(f"총 {doc.page_count}쪽, 선택 페이지(seed={SEED}): {pages}")

    results = {p: {"image": render_page(doc, p), "parsers": {}} for p in pages}
    summary = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        page_files = split_pages(doc, pages, tmpdir)
        for name, factory in PARSERS:
            t0 = time.perf_counter()
            run = factory()
            init_sec = time.perf_counter() - t0
            # 워밍업(모델 로딩 등 첫 호출 비용을 페이지 시간에서 분리)
            t0 = time.perf_counter()
            try:
                run(page_files[pages[0]])
            except Exception:
                pass
            warm_sec = time.perf_counter() - t0
            total = 0.0
            for p in pages:
                t0 = time.perf_counter()
                try:
                    md = run(page_files[p])
                    err = None
                except Exception as e:  # 한 페이지 실패가 전체를 멈추지 않게
                    md, err = "", f"{type(e).__name__}: {e}"
                sec = time.perf_counter() - t0
                total += sec
                results[p]["parsers"][name] = {
                    "md": md, "sec": round(sec, 3), "chars": len(md), "error": err,
                }
                print(f"  [{name}] p.{p}: {sec:.2f}s, {len(md)}자" + (f"  ERROR {err}" if err else ""))
            summary[name] = {
                "init_sec": round(init_sec, 2),
                "warmup_sec": round(warm_sec, 2),
                "total_sec": round(total, 2),
                "avg_sec": round(total / len(pages), 3),
                "total_chars": sum(results[p]["parsers"][name]["chars"] for p in pages),
            }
            print(f"[{name}] init {init_sec:.1f}s / warmup {warm_sec:.1f}s / 10쪽 {total:.1f}s")

    data = {
        "pdf": PDF_PATH.name, "total_pages": doc.page_count, "seed": SEED,
        "pages": pages, "parsers": [n for n, _ in PARSERS],
        "summary": summary, "results": {str(k): v for k, v in results.items()},
    }
    OUT_HTML.write_text(build_html(data), encoding="utf-8")
    print(f"저장: {OUT_HTML}")


def build_html(data):
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__DATA__", payload)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PDF 파서 비교 — pymupdf4llm · Docling · MarkItDown</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e1dc;--acc:#2f5bd3}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#ecebe6;--mute:#9a9992;--line:#34332f;--acc:#7f9cff}}
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 -apple-system,"Apple SD Gothic Neo",system-ui,sans-serif;background:var(--bg);color:var(--ink);height:100vh;display:flex;flex-direction:column}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel);flex-wrap:wrap}
header h1{font-size:15px;margin:0 8px 0 0}
.nav{display:flex;gap:6px;align-items:center}
button,input,select{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:4px 10px}
button:hover{border-color:var(--acc)}
input[type=number]{width:70px}
.chips{display:flex;gap:4px;flex-wrap:wrap}
.chip{padding:2px 8px;border-radius:999px;border:1px solid var(--line);cursor:pointer;font-size:12px;font-variant-numeric:tabular-nums}
.chip.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.summary{margin-left:auto;font-size:12px;color:var(--mute)}
.summary table{border-collapse:collapse}
.summary td,.summary th{padding:1px 8px;text-align:right;font-variant-numeric:tabular-nums}
.summary th:first-child,.summary td:first-child{text-align:left}
main{flex:1;display:grid;grid-template-columns:minmax(300px,1fr) 3fr;min-height:0}
.pdf{overflow:auto;border-right:1px solid var(--line);padding:12px;background:var(--panel)}
.pdf img{width:100%;border:1px solid var(--line);background:#fff}
.cols{display:grid;grid-template-columns:repeat(3,1fr);min-height:0}
.col{display:flex;flex-direction:column;min-height:0;border-right:1px solid var(--line)}
.col:last-child{border-right:0}
.col h2{margin:0;padding:8px 12px;font-size:13px;display:flex;justify-content:space-between;gap:8px;border-bottom:1px solid var(--line);background:var(--panel)}
.col h2 .meta{font-weight:400;color:var(--mute);font-variant-numeric:tabular-nums}
.body{flex:1;overflow:auto;padding:10px 12px}
pre.raw{white-space:pre-wrap;word-break:break-word;font:12px/1.5 ui-monospace,Menlo,monospace;margin:0}
.rendered table{border-collapse:collapse;font-size:12px;margin:6px 0}
.rendered td,.rendered th{border:1px solid var(--line);padding:2px 5px;vertical-align:top}
.rendered h1,.rendered h2,.rendered h3{font-size:14px;margin:10px 0 4px}
.err{color:#c0392b}
.empty{color:var(--mute);font-style:italic}
</style></head><body>
<header>
  <h1>PDF 파서 비교</h1>
  <div class="nav">
    <button id="prev">◀ 이전</button>
    <input id="pageIn" type="number" title="원본 페이지 번호">
    <button id="go">이동</button>
    <button id="next">다음 ▶</button>
    <select id="mode"><option value="raw">Markdown 원문</option><option value="rendered">렌더링</option></select>
  </div>
  <div class="chips" id="chips"></div>
  <div class="summary" id="summary"></div>
</header>
<main>
  <div class="pdf"><div id="pdfLabel" style="font-size:12px;color:var(--mute);margin-bottom:6px"></div><img id="pdfImg" alt="원본 PDF 페이지"></div>
  <div class="cols" id="cols"></div>
</main>
<script>
const D = __DATA__;
let idx = 0;
const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

function renderSummary(){
  let h = '<table><tr><th>파서</th><th>10쪽 합계</th><th>쪽당</th><th>초기화+워밍업</th><th>총 글자</th></tr>';
  for (const n of D.parsers){ const s = D.summary[n];
    h += `<tr><td>${n}</td><td>${s.total_sec}s</td><td>${s.avg_sec}s</td><td>${(s.init_sec+s.warmup_sec).toFixed(1)}s</td><td>${s.total_chars.toLocaleString()}</td></tr>`; }
  $('summary').innerHTML = h + '</table>';
}
function renderChips(){
  $('chips').innerHTML = D.pages.map((p,i)=>`<span class="chip ${i===idx?'on':''}" data-i="${i}">${p}</span>`).join('');
  document.querySelectorAll('.chip').forEach(c=>c.onclick=()=>show(+c.dataset.i));
}
function show(i){
  idx = Math.max(0, Math.min(D.pages.length-1, i));
  const p = D.pages[idx], r = D.results[p], mode = $('mode').value;
  $('pageIn').value = p;
  $('pdfLabel').textContent = `원본 ${p} / ${D.total_pages}쪽  (${idx+1}/${D.pages.length}, seed=${D.seed})`;
  $('pdfImg').src = 'data:image/png;base64,' + r.image;
  $('cols').innerHTML = D.parsers.map(n => {
    const x = r.parsers[n];
    let body;
    if (x.error) body = `<div class="err">${esc(x.error)}</div>`;
    else if (!x.md.trim()) body = '<div class="empty">(빈 결과)</div>';
    else if (mode==='rendered' && window.marked) body = `<div class="rendered">${marked.parse(x.md)}</div>`;
    else body = `<pre class="raw">${esc(x.md)}</pre>`;
    return `<div class="col"><h2>${n}<span class="meta">${x.sec.toFixed(2)}s · ${x.chars.toLocaleString()}자</span></h2><div class="body">${body}</div></div>`;
  }).join('');
  renderChips();
}
$('prev').onclick = ()=>show(idx-1);
$('next').onclick = ()=>show(idx+1);
$('go').onclick = ()=>{ const p=+$('pageIn').value, i=D.pages.indexOf(p); if(i>=0) show(i); else alert(`${p}쪽은 샘플에 없습니다. 선택 페이지: ${D.pages.join(', ')}`); };
$('pageIn').onkeydown = e=>{ if(e.key==='Enter') $('go').click(); };
$('mode').onchange = ()=>show(idx);
document.addEventListener('keydown', e=>{ if(e.target.tagName==='INPUT') return; if(e.key==='ArrowLeft') show(idx-1); if(e.key==='ArrowRight') show(idx+1); });
renderSummary(); show(0);
</script></body></html>
"""

if __name__ == "__main__":
    main()
