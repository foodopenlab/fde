"""대회 제출 v6 = v5 + 청크 겹침 100자 → 200자

정답 문장이 두 청크에 반씩 걸치면 어느 청크도 bigram 70%를 못 채워 놓친다.
겹침을 늘려 문장이 한 청크에 온전히 들어갈 확률을 높인다. 나머지(구간별 청킹·머리말·특약 보정·
후보 60·리랭커 점수 0.7·원래 질문 + 0.3·재작성 질문·중복 제거)는 v5와 같다.

실행: ../venv/bin/python v6.py          → submission_v6.json
      ../venv/bin/python v6.py --eval   → 140문항 대리 평가 (v5 0.928과 비교)
"""
import argparse
import json
import time
from pathlib import Path

import proxy_eval
import v4
from baseline import TEMPLATE, validate
from rewrite import get_rewrites
from v5 import QUERY_FIELDS, RERANK_MODE, Retriever5

HERE = Path(__file__).parent
OVERLAP = 200
CHUNKS_JSONL = HERE / "chunks_v6.jsonl"
OUT = HERE / "submission_v6.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    ret = Retriever5(v4.chunk(OVERLAP, CHUNKS_JSONL))

    if args.eval:
        sets = proxy_eval.load_sets()
        rws = get_rewrites([it["question"] for s in sets.values() for it in s])
        proxy_eval.evaluate(lambda qs: [[(ret.chunks[i]["text"], ret.chunks[i]["section"]) for i in r["top"]]
                                        for r in ret.run5(qs, rws)], f"v6 겹침 {OVERLAP}")
        return

    qs = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    rws = get_rewrites([q["question"] for q in qs])
    t0 = time.perf_counter()
    res = ret.run5([q["question"] for q in qs], rws)
    print(f"검색 {len(qs)}문항 {time.perf_counter() - t0:.0f}s ({QUERY_FIELDS}, 리랭크 {RERANK_MODE})")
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
