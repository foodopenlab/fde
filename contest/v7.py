"""대회 제출 v7 = v5 + 표 머리글 반복

표가 청크 경계에서 잘리면 뒤쪽 청크에는 표 이름·열 제목이 없어 리랭커가 내용을 잘못 읽는다.
표 중간에서 시작하는 청크의 검색용 머리말에 그 표의 첫 줄(열 제목)을 붙인다.
제출 passage는 원문 그대로(머리말은 검색에만 쓰임). 나머지는 v5와 같다(겹침 100자).

실행: ../venv/bin/python v7.py          → submission_v7.json
      ../venv/bin/python v7.py --eval   → 140문항 대리 평가 (v5 0.928과 비교)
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
CHUNKS_JSONL = HERE / "chunks_v7.jsonl"
OUT = HERE / "submission_v7.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    rows = v4.chunk(path=CHUNKS_JSONL, table_head=True)
    print(f"표 머리글을 붙인 청크 {sum(chr(10) in r['prefix'] for r in rows)}개")
    ret = Retriever5(rows)

    if args.eval:
        sets = proxy_eval.load_sets()
        rws = get_rewrites([it["question"] for s in sets.values() for it in s])
        proxy_eval.evaluate(lambda qs: [[(ret.chunks[i]["text"], ret.chunks[i]["section"]) for i in r["top"]]
                                        for r in ret.run5(qs, rws)], "v7 표 머리글")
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
