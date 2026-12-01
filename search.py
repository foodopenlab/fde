"""약관 검색: vector_search(Chroma·e5) / bm25_search(BM25Okapi·kiwipiepy) / hybrid_search(RRF k=60)
/ retrieve(hybrid 20개 → cross-encoder 리랭킹 Top-k)

    from search import vector_search
    vector_search("크라운치료란?", k=5)
    # -> [{"chunk_id", "page", "clause", "text", "score"}, ...]   score = 코사인 유사도(1 - 거리)
"""
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
DB_DIR = BASE / "chroma_db"
COLLECTION = "policy"
EMBED_MODEL = "intfloat/multilingual-e5-small"


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_collection(COLLECTION)


def embed_passages(texts):
    return get_model().encode([f"passage: {t}" for t in texts], normalize_embeddings=True).tolist()


def embed_query(q):
    return get_model().encode([f"query: {q}"], normalize_embeddings=True)[0].tolist()


def vector_search(query, k=5):
    res = get_collection().query(
        query_embeddings=[embed_query(query)], n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    out = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append({
            "chunk_id": cid,
            "page": meta["page"],
            "clause": meta["clause"],
            "text": doc,
            "score": round(1 - dist, 4),
        })
    return out


def all_chunks():
    """DB에 저장된 청크 전체 (쪽·chunk_id 순)"""
    res = get_collection().get(include=["documents", "metadatas"])
    rows = [{"chunk_id": i, "text": d, **m} for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
    return sorted(rows, key=lambda r: r["chunk_id"])


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "크라운치료는 어떤 치료를 말하나요?"
    for r in vector_search(q, 5):
        print(f'{r["score"]:.4f}  p.{r["page"]}  {r["clause"] or "-"}  | {r["text"][:60]!r}')


# ---------- BM25 (rank_bm25 + kiwipiepy) ----------
import json
import re

CHUNKS_PATH = BASE / "chunks.jsonl"
# 내용어만: 명사·수사·숫자·외국어·한자·어근·동사/형용사 어간·일반부사
# (조사 J*, 어미 E*, 접사 XP*/XS*, 지정사 VCP, 보조용언 VX, 대명사 NP, 부호 S* 제외)
CONTENT_TAGS = {"NNG", "NNP", "NNB", "NR", "SN", "SL", "SH", "XR", "VV", "VA", "MAG"}
STOPWORDS = {"image"}  # Docling의 <!-- image --> 자리표시
RRF_K = 60
HYBRID_POOL = 20


@lru_cache(maxsize=1)
def get_kiwi():
    from kiwipiepy import Kiwi
    return Kiwi()


def tokenize(text):
    text = re.sub(r"<!--.*?-->", " ", text)
    return [t.form.lower() for t in get_kiwi().tokenize(text)
            if t.tag in CONTENT_TAGS and t.form.lower() not in STOPWORDS]


@lru_cache(maxsize=1)
def get_bm25():
    from rank_bm25 import BM25Okapi
    rows = [json.loads(l) for l in CHUNKS_PATH.open(encoding="utf-8")]
    return BM25Okapi([tokenize(r["text"]) for r in rows]), rows


def _row(r, score):
    return {"chunk_id": r["chunk_id"], "page": r["page"], "clause": r["clause"],
            "text": r["text"], "score": round(float(score), 4)}


def bm25_search(query, k=5):
    """score = BM25Okapi 점수 (0 이하 = 겹치는 내용어 없음 → 제외)"""
    bm25, rows = get_bm25()
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    return [_row(rows[i], scores[i]) for i in order[:k] if scores[i] > 0]


def hybrid_search(query, k=5, pool=HYBRID_POOL, rrf_k=RRF_K):
    """BM25 Top-pool + Vector Top-pool을 RRF로 합침. score = Σ 1/(rrf_k + rank)"""
    vec = vector_search(query, pool)
    bm = bm25_search(query, pool)
    fused, info = {}, {}
    for results in (vec, bm):
        for rank, r in enumerate(results, 1):
            fused[r["chunk_id"]] = fused.get(r["chunk_id"], 0.0) + 1 / (rrf_k + rank)
            info.setdefault(r["chunk_id"], r)
    top = sorted(fused, key=lambda c: -fused[c])[:k]
    return [{**info[c], "score": round(fused[c], 6)} for c in top]


# ---------- 리랭킹 (cross-encoder, CPU) ----------
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANK_POOL = 20


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu")


def rerank(query, candidates, k=5):
    """candidates(검색 결과 dict 목록)를 cross-encoder로 다시 채점. score = 리랭커 로짓(높을수록 관련)"""
    if not candidates:
        return []
    scores = get_reranker().predict([(query, c["text"]) for c in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])[:k]
    return [{**c, "score": round(float(s), 4)} for c, s in ranked]


def retrieve(query, k=5, pool=RERANK_POOL):
    """최종 검색: hybrid_search 후보 pool개 → 리랭커 Top-k.
    반환: [{chunk_id, page, clause, text, score(리랭커 점수)}]"""
    return rerank(query, hybrid_search(query, pool), k)
