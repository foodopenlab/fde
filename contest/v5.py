"""대회 제출 v5 = v4 + 질문 재작성(Haiku 5.5)으로 후보 넓히기

- 질문마다 rewrite.py로 약관 용어 질문(rewrite)·핵심 용어(keywords)·가상 약관 문장(hypo)을 만든다.
- 후보: 원래 질문과 재작성 질의 각각으로 Dense(e5-small)·BM25 Top-60을 뽑아 모두 RRF로 합친다.
- 리랭크: RERANK_MODE에 따라 원래 질문 또는 "원래 질문 + rewrite"로 점수를 매긴다.
- 나머지(구간별 청크·머리말·특약 보정·중복 제거)는 v4와 같다.

실행: ../venv/bin/python v5.py          → submission_v5.json
      ../venv/bin/python v5.py --eval   → 140문항 대리 평가로 변형 비교
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import proxy_eval
from baseline import TEMPLATE, validate
from rewrite import get_rewrites
from v4 import POOL, RERANK_N, RRF_K, SECTION_POOL, Retriever, load_chunks, named_rider, tokenize

HERE = Path(__file__).parent
OUT = HERE / "submission_v5.json"
LOG = HERE / "retrieval_log_v5.json"

# 대리 평가로 고른 설정 (--eval 결과 참고)
QUERY_FIELDS = ("rewrite",)
RERANK_MODE = "avgrw:0.7"  # 0.7·점수(원래 질문) + 0.3·점수(rewrite): 140문항 MRR 0.915→0.928


def queries_for(q, rw, fields):
    out = [q]
    for f in fields:
        v = rw.get(f)
        if isinstance(v, list):
            v = " ".join(v)
        if v and v.strip():
            out.append(v)
    return out


class Retriever5(Retriever):
    _cache = {}

    def score(self, rq, idxs):
        need = [i for i in idxs if (rq, i) not in self._cache]
        if need:
            for i, s in zip(need, self.reranker.predict([(rq, self.full[i]) for i in need], batch_size=16)):
                self._cache[(rq, i)] = float(s)
        return [self._cache[(rq, i)] for i in idxs]

    def rider_of(self, q):
        """질문이 가리키는 특약 (v12에서 Haiku 판정으로 확장)"""
        return named_rider(q)

    def rerank_scores(self, q, rw, cand, mode):
        """mode: "orig" | "orig+rewrite" | "avg:<w>" = w·점수(원래 질문) + (1-w)·점수(원래 질문 + rewrite)
                 | "avgrw:<w>" = w·점수(원래 질문) + (1-w)·점수(rewrite만)"""
        if mode == "orig":
            return self.score(q, cand)
        if mode == "orig+rewrite":
            return self.score(f"{q} {rw['rewrite']}", cand)
        kind, w = mode.split(":")
        w = float(w)
        other = f"{q} {rw['rewrite']}" if kind == "avg" else rw["rewrite"]
        a, b = self.score(q, cand), self.score(other, cand)
        return [w * x + (1 - w) * y for x, y in zip(a, b)]

    def run5(self, questions, rws, fields=QUERY_FIELDS, rerank_mode=RERANK_MODE):
        allq = [queries_for(q, rws[q], fields) for q in questions]
        flat = [x for qs in allq for x in qs]
        emb = self.embed.encode([f"query: {x}" for x in flat], normalize_embeddings=True, batch_size=32)
        dense = emb @ self.emb.T
        out, k = [], 0
        for q, qs in zip(questions, allq):
            lists, dlists, blists = [], [], []
            for x in qs:
                d = np.argsort(-dense[k]); k += 1
                b = np.argsort(-self.bm25.get_scores(tokenize(x)))
                dlists.append(d); blists.append(b)
                lists += [d[:POOL], b[:POOL]]
            rrf = {}
            for lst in lists:
                for r, i in enumerate(lst):
                    rrf[int(i)] = rrf.get(int(i), 0) + 1 / (RRF_K + r + 1)
            cand = sorted(rrf, key=rrf.get, reverse=True)[:RERANK_N]
            rider = self.rider_of(q)
            if rider:
                mask = self.sec == rider
                extra = [int(i) for i in dlists[0] if mask[i]][:SECTION_POOL] + \
                        [int(i) for i in blists[0] if mask[i]][:SECTION_POOL]
                cand += [i for i in dict.fromkeys(extra) if i not in cand]
            sc = self.rerank_scores(q, rws[q], cand, rerank_mode)
            ranked = [cand[j] for j in np.argsort(-np.asarray(sc))]
            if rider:
                ranked = [i for i in ranked if self.sec[i] == rider] + [i for i in ranked if self.sec[i] != rider]
            out.append({"top": self.dedup(ranked), "top10": self.dedup(ranked, 10), "top20": self.dedup(ranked, 20), "score": dict(zip(cand, sc)), "rider": rider})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    ret = Retriever5(load_chunks())

    if args.eval:
        sets = proxy_eval.load_sets()
        rws = get_rewrites([it["question"] for s in sets.values() for it in s])
        variants = [("v4 (재작성 없음)", (), "orig")] + [
            (f"리랭크 점수 평균 {m}", ("rewrite",), m)
            for m in ("avg:0.5", "avg:0.7", "avgrw:0.5", "avgrw:0.7")
        ]
        for label, fields, mode in variants:
            proxy_eval.evaluate(
                lambda qs: [[(ret.chunks[i]["text"], ret.chunks[i]["section"]) for i in r["top"]]
                            for r in ret.run5(qs, rws, fields, mode)], label)
        return

    qs = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    rws = get_rewrites([q["question"] for q in qs])
    t0 = time.perf_counter()
    res = ret.run5([q["question"] for q in qs], rws)
    print(f"검색 {len(qs)}문항 {time.perf_counter() - t0:.0f}s ({QUERY_FIELDS}, 리랭크 {RERANK_MODE})")

    sub = {"results": [{"id": q["id"], "question": q["question"],
                        "contexts": [ret.chunks[i]["text"] for i in r["top"]]} for q, r in zip(qs, res)]}
    OUT.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.write_text(json.dumps([{"id": q["id"], "question": q["question"], "rewrite": rws[q["question"]],
                                "rider": r["rider"],
                                "top5": [{"chunk_id": ret.chunks[i]["chunk_id"], "page": ret.chunks[i]["page"],
                                          "prefix": ret.chunks[i]["prefix"], "score": round(r["score"][i], 4),
                                          "text": ret.chunks[i]["text"]} for i in r["top"]]}
                               for q, r in zip(qs, res)], ensure_ascii=False, indent=1), encoding="utf-8")
    checks, errs, size, _ = validate(OUT)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'NG '} {k}")
    for e in errs[:20]:
        print("   -", e)
    print(f"{OUT.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류 있음'}")


if __name__ == "__main__":
    main()
