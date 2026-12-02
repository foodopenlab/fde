"""대회 제출 v9 = v7 + 두 번째 리랭커(mmarco-mMiniLMv2) 점수 섞기

v7 점수(bge-reranker-v2-m3: 0.7·원래 질문 + 0.3·재작성 질문)와 mmarco 점수(원래 질문)를
질문마다 후보들 안에서 표준화(z-score)한 뒤 z(v7) + BETA·z(mmarco)로 순서를 정한다.
나머지(표 머리글 청크·특약 보정·중복 제거)는 v7과 같다.

실행: ../venv/bin/python v9.py          → submission_v9.json
      ../venv/bin/python v9.py --eval   → 140문항 대리 평가 (BETA 0 = v7과 비교)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

import proxy_eval
import v4
from baseline import TEMPLATE, validate
from rewrite import get_rewrites
from v5 import Retriever5

HERE = Path(__file__).parent
CHUNKS_JSONL = HERE / "chunks_v7.jsonl"
OUT = HERE / "submission_v9.json"
SECOND_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
BETA = 0.3


def z(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


class Retriever9(Retriever5):
    beta = BETA
    _cache2 = {}

    def __init__(self, chunks):
        super().__init__(chunks)
        self.second = CrossEncoder(SECOND_MODEL, device=v4.DEVICE, max_length=512)

    def score2(self, q, idxs):
        need = [i for i in idxs if (q, i) not in self._cache2]
        if need:
            for i, s in zip(need, self.second.predict([(q, self.full[i]) for i in need], batch_size=32)):
                self._cache2[(q, i)] = float(s)
        return [self._cache2[(q, i)] for i in idxs]

    def rerank_scores(self, q, rw, cand, mode):
        a = super().rerank_scores(q, rw, cand, mode)
        if not self.beta:
            return a
        return list(z(a) + self.beta * z(self.score2(q, cand)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    if not CHUNKS_JSONL.exists():
        v4.chunk(path=CHUNKS_JSONL, table_head=True)
    ret = Retriever9([json.loads(l) for l in CHUNKS_JSONL.open(encoding="utf-8")])

    if args.eval:
        sets = proxy_eval.load_sets()
        rws = get_rewrites([it["question"] for s in sets.values() for it in s])
        for beta in (0, 0.2, 0.3, 0.5):
            ret.beta = beta
            proxy_eval.evaluate(lambda qs: [[(ret.chunks[i]["text"], ret.chunks[i]["section"]) for i in r["top"]]
                                            for r in ret.run5(qs, rws)], f"BETA {beta}")
        return

    qs = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    rws = get_rewrites([q["question"] for q in qs])
    t0 = time.perf_counter()
    res = ret.run5([q["question"] for q in qs], rws)
    print(f"검색 {len(qs)}문항 {time.perf_counter() - t0:.0f}s (BETA {ret.beta})")
    sub = {"results": [{"id": q["id"], "question": q["question"],
                        "contexts": [ret.chunks[i]["text"] for i in r["top"]]} for q, r in zip(qs, res)]}
    OUT.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    checks, errs, size, _ = validate(OUT)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'NG '} {k}")
    for e in errs[:20]:
        print("   -", e)
    print(f"{OUT.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류 있음'}")


if __name__ == "__main__":
    main()
