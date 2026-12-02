"""대회 제출 v2 = baseline + (1) Top-5 중복 제거 + (3) 쪽 경계 없이 청킹

baseline과 다른 점
- 정제 : 쪽 끝 바닥글(SHINHAN LIFE n, 18자리 관리번호, 상품명+쪽 번호, 쪽 번호만 있는 줄) 제거,
         마크다운 표시(<u>, **, 줄머리 #·-, 표 구분선 |---|) 제거 → 500자 안에 본문이 더 들어감
- 청킹 : 정제한 294쪽을 하나로 이어 붙인 뒤 500자/100자 겹침으로 자름 → 쪽을 넘는 문단이 한 청크에 들어감
         (청크의 page는 시작 쪽)
- 검색 : 같은 Vector 검색으로 Top-30을 뽑은 뒤, 정규화 텍스트가 같거나 거의 같은(bigram 90% 이상 겹침)
         청크를 빼고 5개를 채움. 채점이 텍스트만 보므로 같은 문장은 한 칸을 버리는 셈이기 때문.

실행: ../venv/bin/python v2.py            (contest/ 폴더에서, pages.json 재사용)
      ../venv/bin/python v2.py --rebuild  (청킹·인덱스 다시 만들기)
"""
import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from baseline import EMBED_MODEL, PAGES_JSON, TEMPLATE, parse, validate

HERE = Path(__file__).parent
CHUNKS_JSONL = HERE / "chunks_v2.jsonl"
DB_DIR = HERE / "chroma_db"
OUT = HERE / "submission_v2.json"
LOG = HERE / "retrieval_log_v2.json"
BASE_LOG = HERE / "retrieval_log.json"

COLLECTION = "contest_v2"
CHUNK_SIZE, CHUNK_OVERLAP = 500, 100
TOP_K, CANDIDATES = 5, 30
NEAR_DUP = 0.9

# ---------- 1. 정제 ----------
FOOTER = [
    re.compile(r"^SHINHAN LIFE\s*\d*$"),
    re.compile(r"^\d{12,}$"),                                   # 관리번호
    re.compile(r"^#*\s*ThePride신한우리아이\s*치아보험PlusⅢ\s*\(무배당, 갱신형\)\s*\d*$"),
    re.compile(r"^\d{1,3}$"),                                   # 쪽 번호
]
TAGS = re.compile(r"</?(u|b|i|br|sup|sub|span)\b[^>]*>", re.I)


def clean_page(text):
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    # 바닥글은 쪽 끝에 연속으로 붙은 줄만 지움 (본문 숫자를 잘못 지우지 않도록)
    while lines and any(p.match(lines[-1]) for p in FOOTER):
        lines.pop()
    out = []
    for l in lines:
        if re.fullmatch(r"\|?[\s:\-|]+\|?", l):                 # 표 구분선
            continue
        l = TAGS.sub("", l).replace("**", "")
        l = re.sub(r"^#+\s*", "", l)
        l = re.sub(r"^[-*]\s+", "", l)
        l = re.sub(r"[ \t]{2,}", " ", l).strip()
        if l:
            out.append(l)
    return "\n".join(out)


# ---------- 2. 청킹 (쪽 경계 없이) ----------
def chunk(pages):
    parts, starts, pos = [], [], 0
    for p in pages:
        t = clean_page(p["text"])
        if not t:
            continue
        starts.append((pos, p["page"]))
        parts.append(t)
        pos += len(t) + 1
    doc = "\n".join(parts)

    sp = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                        separators=["\n", " ", ""], add_start_index=True)
    rows = []
    for i, d in enumerate(sp.create_documents([doc]), 1):
        s = d.metadata["start_index"]
        page = max((pg for st, pg in starts if st <= s), default=1)
        rows.append({"chunk_id": f"c{i:04d}", "page": page, "text": d.page_content})
    with CHUNKS_JSONL.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["text"]) for r in rows]
    print(f"청크 {len(rows)}개 (최대 {max(lens)}자, 150자 미만 {sum(l < 150 for l in lens)}개) → {CHUNKS_JSONL.name}")
    return rows


def get_collection(model, rebuild):
    db = chromadb.PersistentClient(path=str(DB_DIR))
    names = [c.name for c in db.list_collections()]
    if not rebuild and COLLECTION in names:
        col = db.get_collection(COLLECTION)
        print(f"기존 인덱스 사용 {col.count()}개 (--rebuild로 다시 만들기)")
        return col
    pages = json.loads(PAGES_JSON.read_text(encoding="utf-8")) if PAGES_JSON.exists() else parse()
    rows = chunk(pages)
    if COLLECTION in names:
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


# ---------- 3. 검색 + 중복 제거 ----------
def norm(t):
    """채점과 같은 정규화: NFKC → 공백·문장부호 제거"""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", t))


def bigrams(t):
    return Counter(t[i:i + 2] for i in range(len(t) - 1))


def is_near_dup(a, b):
    """짧은 쪽 bigram의 NEAR_DUP 이상이 긴 쪽에 있으면 같은 내용으로 본다"""
    small, big = (a, b) if sum(a.values()) <= sum(b.values()) else (b, a)
    n = sum(small.values())
    return n > 0 and sum((small & big).values()) / n >= NEAR_DUP


def search(model, col, questions):
    q_emb = model.encode([f"query: {q}" for q in questions], normalize_embeddings=True,
                         batch_size=64, show_progress_bar=False).tolist()
    res = col.query(query_embeddings=q_emb, n_results=CANDIDATES,
                    include=["documents", "metadatas", "distances"])
    out, removed = [], 0
    for i in range(len(questions)):
        picked, grams = [], []
        for cid, doc, m, d in zip(res["ids"][i], res["documents"][i], res["metadatas"][i], res["distances"][i]):
            g = bigrams(norm(doc))
            if any(is_near_dup(g, h) for h in grams):
                removed += 1
                continue
            picked.append({"chunk_id": cid, "page": m["page"], "score": round(1 - d, 4), "text": doc})
            grams.append(g)
            if len(picked) == TOP_K:
                break
        out.append(picked)
    return out, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    qs = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    col = get_collection(model, args.rebuild or not CHUNKS_JSONL.exists())

    t0 = time.perf_counter()
    hits, removed = search(model, col, [q["question"] for q in qs])
    print(f"검색 {len(qs)}문항 {time.perf_counter() - t0:.1f}s, 중복으로 건너뛴 후보 {removed}개")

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

    # baseline 대비 변화 (정답이 없으므로 쪽 번호 기준 참고용)
    if BASE_LOG.exists():
        base = {it["id"]: it["top5"] for it in json.loads(BASE_LOG.read_text(encoding="utf-8"))}
        same_top1 = sum(base[it["id"]][0]["page"] == it["top5"][0]["page"] for it in items)
        dup_q = lambda top: len({norm(h["text"]) for h in top}) < len(top)
        print(f"baseline 대비: Top-1 쪽 같음 {same_top1}/{len(items)}, "
              f"중복 있는 문항 {sum(dup_q(v) for v in base.values())} → {sum(dup_q(it['top5']) for it in items)}")


if __name__ == "__main__":
    main()
