"""v7 검색 결과를 상위 20개까지 저장 (v15용) → v7_contest_results20.json
v7과 같은 청크(chunks_v7.jsonl)·검색·리랭크(0.7·원래 질문 + 0.3·재작성)·특약 보정·중복 제거.
"""
import json
from pathlib import Path

import v10
from baseline import TEMPLATE
from rewrite import get_rewrites
from v5 import Retriever5

HERE = Path(__file__).parent
tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
qs = [q["question"] for q in tq]
ret = Retriever5(v10.load_chunks())
res = ret.run5(qs, get_rewrites(qs))
out = [{"top": r["top"], "top10": r["top10"], "top20": r["top20"], "rider": r["rider"]} for r in res]
(HERE / "v7_contest_results20.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
old = json.loads((HERE / "v7_contest_results.json").read_text(encoding="utf-8"))
print(f"저장 v7_contest_results20.json, 기존 top10과 같은 문항 {sum(a['top10'] == b['top10'] for a, b in zip(old, out))}/{len(out)}")
