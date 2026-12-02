"""대회 제출 v3 = v2 청크 + e5-small 임베딩 + BM25 하이브리드 + bge-reranker-v2-m3 리랭킹

- 청크  : v2와 같음 (chunks_v2.jsonl — 바닥글·마크다운 정제, 쪽 경계 없이 500/100)
- Dense : intfloat/multilingual-e5-small (e5 규약: passage: / query: 접두어, 정규화 → 내적 = 코사인)
- BM25  : rank_bm25 + kiwipiepy 내용어 (기존 search.py의 tokenize 재사용) — 특약 이름 같은 정확한 단어용
- 융합  : Dense Top-POOL + BM25 Top-POOL → RRF(k=60) → 상위 RERANK_N(60)
- 리랭크: BAAI/bge-reranker-v2-m3 CrossEncoder로 다시 정렬 → v2와 같은 중복 제거 → Top-5

실행: ../venv/bin/python v3.py          → submission_v3.json
      ../venv/bin/python v3.py --eval   → 평가 v2 40문항 대리 채점(단계별), 제출 파일은 만들지 않음
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from search import tokenize  # noqa: E402  (kiwipiepy 내용어 토크나이저)
from baseline import TEMPLATE, validate  # noqa: E402
from v2 import CHUNKS_JSONL, bigrams, is_near_dup, norm  # noqa: E402

EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
OUT = HERE / "submission_v3.json"
LOG = HERE / "retrieval_log_v3.json"
EVAL_SET = HERE.parent / "eval2" / "eval_set.json"

POOL, RRF_K, RERANK_N, TOP_K = 60, 60, 60, 5  # 후보 40→60: 대리 평가 MRR 0.813→0.854 (80·100도 같음)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_chunks():
    return [json.loads(l) for l in CHUNKS_JSONL.open(encoding="utf-8")]


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.embed = SentenceTransformer(EMBED_MODEL, device=DEVICE)
        self.emb = self.embed.encode([f"passage: {t}" for t in texts], normalize_embeddings=True, batch_size=32)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.reranker = None

    def dense(self, questions):
        q = self.embed.encode([f"query: {x}" for x in questions], normalize_embeddings=True, batch_size=32)
        return [list(np.argsort(-s)[:POOL]) for s in q @ self.emb.T]

    def sparse(self, question):
        s = self.bm25.get_scores(tokenize(question))
        return list(np.argsort(-s)[:POOL])

    def rerank(self, question, idxs):
        if self.reranker is None:
            self.reranker = CrossEncoder(RERANK_MODEL, device=DEVICE, max_length=512)
        scores = self.reranker.predict([(question, self.chunks[i]["text"]) for i in idxs], batch_size=16)
        order = np.argsort(-np.asarray(scores))
        return [idxs[j] for j in order], [float(scores[j]) for j in order]

    def dedup(self, idxs, k=TOP_K):
        picked, grams = [], []
        for i in idxs:
            g = bigrams(norm(self.chunks[i]["text"]))
            if any(is_near_dup(g, h) for h in grams):
                continue
            picked.append(i)
            grams.append(g)
            if len(picked) == k:
                break
        return picked

    def run(self, questions, stages=("dense", "bm25", "hybrid", "rerank")):
        """단계별 Top-5 chunk 인덱스 목록 {stage: [[idx]*5]*n}"""
        dn = self.dense(questions)
        out = {s: [] for s in stages}
        scores = []
        for qi, q in enumerate(questions):
            sp = self.sparse(q)
            rrf = {}
            for lst in (dn[qi], sp):
                for r, i in enumerate(lst):
                    rrf[i] = rrf.get(i, 0) + 1 / (RRF_K + r + 1)
            hyb = sorted(rrf, key=rrf.get, reverse=True)
            if "dense" in out:
                out["dense"].append(self.dedup(dn[qi]))
            if "bm25" in out:
                out["bm25"].append(self.dedup(sp))
            if "hybrid" in out:
                out["hybrid"].append(self.dedup(hyb))
            if "rerank" in out:
                rr, sc = self.rerank(q, hyb[:RERANK_N])
                top = self.dedup(rr)
                out["rerank"].append(top)
                scores.append({i: s for i, s in zip(rr, sc)})
        return out, scores


def proxy_eval(ret):
    """평가 v2 40문항: 정답 근거(evidence_quote) bigram coverage ≥ 0.7이면 hit (공식 채점 방식)"""
    E = [e for e in json.loads(EVAL_SET.read_text(encoding="utf-8")) if e.get("in_policy") and e.get("evidence_quote")]

    def hit(p, g):
        G, P = bigrams(norm(g)), bigrams(norm(p))
        n = sum(G.values())
        return n > 0 and sum((G & P).values()) / n >= 0.7

    t0 = time.perf_counter()
    res, _ = ret.run([e["question"] for e in E])
    print(f"대리 평가 {len(E)}문항 ({time.perf_counter() - t0:.0f}s)")
    for stage, tops in res.items():
        mrr = h1 = h5 = 0
        for e, top in zip(E, tops):
            r = next((k for k, i in enumerate(top) if hit(ret.chunks[i]["text"], e["evidence_quote"])), None)
            if r is not None:
                mrr += 1 / (r + 1); h5 += 1; h1 += r == 0
        n = len(E)
        print(f"  {stage:7s} MRR@5 {mrr / n:.3f}  Hit@1 {h1 / n:.3f}  Hit@5 {h5 / n:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    ret = Retriever(load_chunks())
    if args.eval:
        proxy_eval(ret)
        return

    qs = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    t0 = time.perf_counter()
    res, scores = ret.run([q["question"] for q in qs], stages=("rerank",))
    print(f"검색 {len(qs)}문항 {time.perf_counter() - t0:.0f}s")
    tops = res["rerank"]

    sub = {"results": [{"id": q["id"], "question": q["question"],
                        "contexts": [ret.chunks[i]["text"] for i in top]} for q, top in zip(qs, tops)]}
    OUT.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.write_text(json.dumps([{"id": q["id"], "question": q["question"],
                                "top5": [{"chunk_id": ret.chunks[i]["chunk_id"], "page": ret.chunks[i]["page"],
                                          "score": round(sc[i], 4), "text": ret.chunks[i]["text"]} for i in top]}
                               for q, top, sc in zip(qs, tops, scores)], ensure_ascii=False, indent=1),
                   encoding="utf-8")

    checks, errs, size, _ = validate(OUT)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'NG '} {k}")
    for e in errs[:20]:
        print("   -", e)
    print(f"{OUT.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류 있음'}")


if __name__ == "__main__":
    main()
