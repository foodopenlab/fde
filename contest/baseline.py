"""대회 Baseline 제출 파일 생성 (가장 기본 구성)

- 파싱 : pymupdf4llm (OCR 끔), 쪽 단위 마크다운
- 청킹 : RecursiveCharacterTextSplitter 500자 / 100자 겹침 (쪽 안에서 자름 → 청크마다 쪽 번호 1개)
- 검색 : Chroma(코사인) + intfloat/multilingual-e5-small, Vector Top-5
         e5 규약대로 문서는 'passage: ', 질문은 'query: ' 접두어
- 출력 : submission.json (template 형식 그대로, contexts = Top-5 청크 원문, 순위순)
         retrieval_log.json (질문별 Top-5 쪽·점수·chunk_id, 확인용)
         submit_check.html (질문별 Top-5와 쪽 번호)
- 제출 전 검사: id q001~q250 · 중복 없음 · contexts 5개 · 각 500자 이하 · 파일 3MB 이하

실행: ../venv/bin/python baseline.py            (contest/ 폴더에서)
      ../venv/bin/python baseline.py --rebuild  (파싱·인덱스 다시 만들기)
"""
import argparse
import html
import json
import time
from pathlib import Path

import chromadb
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).parent
PDF = HERE / "policy.pdf"
TEMPLATE = HERE / "submission_template.json"
PAGES_JSON = HERE / "pages.json"
CHUNKS_JSONL = HERE / "chunks.jsonl"
DB_DIR = HERE / "chroma_db"
OUT = HERE / "submission.json"
LOG = HERE / "retrieval_log.json"
CHECK_HTML = HERE / "submit_check.html"

COLLECTION = "contest_baseline"
EMBED_MODEL = "intfloat/multilingual-e5-small"
CHUNK_SIZE, CHUNK_OVERLAP = 500, 100
TOP_K = 5
N_QUESTIONS, MAX_CHARS, MAX_BYTES = 250, 500, 3 * 1024 * 1024


# ---------- 1. 파싱 ----------
def parse():
    t0 = time.perf_counter()
    pages = pymupdf4llm.to_markdown(str(PDF), page_chunks=True, use_ocr=False, show_progress=False)
    rows = [{"page": p["metadata"]["page_number"], "text": p["text"]} for p in pages]
    PAGES_JSON.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"파싱 {len(rows)}쪽 {time.perf_counter() - t0:.1f}s → {PAGES_JSON.name}")
    return rows


# ---------- 2. 청킹 ----------
def chunk(pages):
    sp = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    rows = []
    for p in pages:
        for i, t in enumerate(sp.split_text(p["text"]), 1):
            if t.strip():
                rows.append({"chunk_id": f"p{p['page']:03d}_{i:03d}", "page": p["page"], "text": t})
    with CHUNKS_JSONL.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"청크 {len(rows)}개 (최대 {max(len(r['text']) for r in rows)}자) → {CHUNKS_JSONL.name}")
    return rows


# ---------- 3. 인덱스 ----------
def build_index(model, rows):
    db = chromadb.PersistentClient(path=str(DB_DIR))
    if COLLECTION in [c.name for c in db.list_collections()]:
        db.delete_collection(COLLECTION)
    col = db.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}},
                               metadata={"embedding_model": EMBED_MODEL})
    emb = model.encode([f"passage: {r['text']}" for r in rows], normalize_embeddings=True,
                       batch_size=64, show_progress_bar=False).tolist()
    for i in range(0, len(rows), 1000):
        part = slice(i, i + 1000)
        col.add(ids=[r["chunk_id"] for r in rows[part]], documents=[r["text"] for r in rows[part]],
                embeddings=emb[part], metadatas=[{"page": r["page"]} for r in rows[part]])
    print(f"Chroma {DB_DIR.name}/{COLLECTION} {col.count()}개")
    return col


def get_collection(model, rebuild):
    db = chromadb.PersistentClient(path=str(DB_DIR))
    if not rebuild and COLLECTION in [c.name for c in db.list_collections()]:
        col = db.get_collection(COLLECTION)
        print(f"기존 인덱스 사용 {col.count()}개 (--rebuild로 다시 만들기)")
        return col
    return build_index(model, chunk(parse()))


# ---------- 4. 검색 ----------
def search(model, col, questions):
    q_emb = model.encode([f"query: {q}" for q in questions], normalize_embeddings=True,
                         batch_size=64, show_progress_bar=False).tolist()
    res = col.query(query_embeddings=q_emb, n_results=TOP_K, include=["documents", "metadatas", "distances"])
    return [[{"chunk_id": cid, "page": m["page"], "score": round(1 - d, 4), "text": doc}
             for cid, doc, m, d in zip(res["ids"][i], res["documents"][i], res["metadatas"][i], res["distances"][i])]
            for i in range(len(questions))]


# ---------- 5. 형식 검사 ----------
def validate(path):
    errs = []
    size = path.stat().st_size
    data = json.loads(path.read_text(encoding="utf-8"))
    rs = data.get("results", [])
    ids = [r.get("id") for r in rs]
    expected = [f"q{i:03d}" for i in range(1, N_QUESTIONS + 1)]
    if sorted(set(ids)) != expected:
        missing = sorted(set(expected) - set(ids))
        extra = sorted(set(ids) - set(expected))
        errs.append(f"id 집합 불일치 (없음 {missing[:5]}…, 범위 밖 {extra[:5]}…)")
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errs.append(f"중복 id {dup[:5]}")
    for r in rs:
        c = r.get("contexts")
        if not isinstance(c, list) or len(c) != TOP_K:
            errs.append(f"{r.get('id')}: contexts {len(c) if isinstance(c, list) else type(c).__name__}개")
        elif any(not isinstance(x, str) or len(x) > MAX_CHARS for x in c):
            errs.append(f"{r['id']}: {MAX_CHARS}자 초과 또는 문자열 아님 {[len(x) for x in c]}")
    if size > MAX_BYTES:
        errs.append(f"파일 {size / 1024 / 1024:.2f}MB > 3MB")
    checks = {
        "id q001~q250": sorted(set(ids)) == expected,
        "중복 없음": not dup,
        "contexts 5개": all(isinstance(r.get("contexts"), list) and len(r["contexts"]) == TOP_K for r in rs),
        f"각 {MAX_CHARS}자 이하": all(len(x) <= MAX_CHARS for r in rs for x in r.get("contexts", [])),
        "3MB 이하": size <= MAX_BYTES,
    }
    return checks, errs, size, data


# ---------- 6. 확인 페이지 ----------
def build_check_html(items, checks, size, n_chunks):
    rows = []
    for it in items:
        cells = "".join(
            f'<li><span class="pg">p.{h["page"]}</span> <span class="sc">{h["score"]:.3f}</span> '
            f'<details><summary>{html.escape(h["text"][:60].replace(chr(10), " "))}…</summary>'
            f'<pre>{html.escape(h["text"])}</pre></details></li>' for h in it["top5"])
        pages = " ".join(f'<b>{h["page"]}</b>' for h in it["top5"])
        rows.append(f'<tr><td class="id">{it["id"]}</td><td>{html.escape(it["question"])}'
                    f'<ol>{cells}</ol></td><td class="pages">{pages}</td></tr>')
    badge = "".join(f'<span class="{"ok" if v else "bad"}">{"✓" if v else "✗"} {html.escape(k)}</span>' for k, v in checks.items())
    CHECK_HTML.write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Baseline 제출 확인</title>
<style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#151515);--ink:light-dark(#151515,#eee);--mute:light-dark(#666,#9a9a9a);--line:light-dark(#ddd,#333);--ok:light-dark(#1f7a33,#6cc27e);--bad:light-dark(#c62828,#ef6b6b)}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,"Apple SD Gothic Neo",system-ui,sans-serif}}
.wrap{{max-width:1100px;margin:0 auto;padding:20px max(4vw,16px)}}
h1{{font-size:26px;margin:0 0 6px}} .sub{{color:var(--mute);font-size:13px}}
.badges{{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 16px}} .badges span{{border:1px solid currentColor;border-radius:4px;padding:2px 8px;font-size:13px;font-weight:600}}
.ok{{color:var(--ok)}} .bad{{color:var(--bad)}}
input{{font:inherit;font-size:16px;padding:6px 10px;width:min(100%,420px);border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--ink)}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;margin-top:12px}}
th,td{{border-bottom:1px solid var(--line);padding:8px;text-align:left;vertical-align:top}} th{{font-size:13px;color:var(--mute)}}
td.id{{font-weight:700;white-space:nowrap}} td.pages{{white-space:nowrap;font-variant-numeric:tabular-nums}} td.pages b{{margin-right:6px}}
ol{{margin:6px 0 0;padding-left:20px;font-size:13px}} li{{margin:2px 0}} .pg{{font-weight:700}} .sc{{color:var(--mute);font-variant-numeric:tabular-nums}}
details{{display:inline}} summary{{cursor:pointer;display:inline;color:var(--mute)}} pre{{white-space:pre-wrap;font-size:12.5px;background:color-mix(in srgb,var(--ink) 6%,transparent);padding:8px;margin:4px 0}}
</style></head><body><div class="wrap">
<h1>Baseline 제출 확인</h1>
<div class="sub">pymupdf4llm(OCR 끔) · RecursiveCharacterTextSplitter {CHUNK_SIZE}/{CHUNK_OVERLAP} · Chroma + {EMBED_MODEL} Vector Top-{TOP_K} · 청크 {n_chunks}개 · submission.json {size / 1024 / 1024:.2f}MB · 점수 = 코사인 유사도</div>
<div class="badges">{badge}</div>
<input id="f" placeholder="질문·id·쪽 번호로 거르기" oninput="flt(this.value)">
<div class="scroll"><table><thead><tr><th>id</th><th>질문 · Top-5 청크 (순위순)</th><th>Top-5 쪽</th></tr></thead><tbody id="tb">{''.join(rows)}</tbody></table></div>
</div><script>
function flt(v){{v=v.trim();document.querySelectorAll('#tb tr').forEach(tr=>{{tr.hidden=v&&!tr.textContent.includes(v)}})}}
</script></body></html>""", encoding="utf-8")
    print(f"확인 페이지 → {CHECK_HTML.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    qs = template["results"]
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    col = get_collection(model, args.rebuild or not CHUNKS_JSONL.exists())

    t0 = time.perf_counter()
    hits = search(model, col, [q["question"] for q in qs])
    print(f"검색 {len(qs)}문항 {time.perf_counter() - t0:.1f}s")

    sub = {"results": [{"id": q["id"], "question": q["question"], "contexts": [h["text"] for h in hs]}
                       for q, hs in zip(qs, hits)]}
    OUT.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    items = [{"id": q["id"], "question": q["question"], "top5": hs} for q, hs in zip(qs, hits)]
    LOG.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")

    checks, errs, size, _ = validate(OUT)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'NG '} {k}")
    for e in errs[:20]:
        print("   -", e)
    print(f"{OUT.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류 있음'}")
    n_chunks = sum(1 for _ in CHUNKS_JSONL.open(encoding="utf-8"))
    build_check_html(items, checks, size, n_chunks)


if __name__ == "__main__":
    main()
