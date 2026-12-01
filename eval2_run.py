"""평가 v2 실행: eval2/eval_set.json(40문항) × 베이스라인 RAG
- 검색 인덱스: eval2/chroma_db (policy_eval2) + eval2/rag_chunks.jsonl (BM25)
- 답변: answer.py 베이스라인 (보류 기준 HOLD_TOP1·이웃 확장 끔, 청크 필터 -3.0만) — eval_rag.py --baseline과 같음
- 지표: Recall@5 · MRR (엄격 = 출처 쪽 / 중복 허용 = 출처 쪽 + 같은 근거 문장이 있는 다른 쪽),
        근거 충실도 0/1/2 (eval_rag.judge, haiku), RUNS회 반복
→ eval2/results_baseline.json

실행: ./venv/bin/python eval2_run.py                  (베이스라인: 200자 고정 청킹)
      ./venv/bin/python eval2_run.py --variant hang   (항 단위 청킹, eval2_chunk_hang.py 먼저)
→ eval2/results_<variant>.json
"""
import argparse
import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import search

OUT = Path(__file__).parent / "eval2"
VARIANTS = {  # 청킹만 다르고 답변기 설정(베이스라인)은 같다
    "baseline": ("policy_eval2", "rag_chunks.jsonl", "조 단위 → 200자/40 고정 길이"),
    "hang": ("policy_eval2_hang", "rag_chunks_hang.jsonl", "항(①②…) 단위, 500자 초과 시 분할"),
}
_ap = argparse.ArgumentParser()
_ap.add_argument("--variant", default="baseline", choices=VARIANTS)
ARGS = _ap.parse_args()
search.DB_DIR = OUT / "chroma_db"
search.COLLECTION, _chunks, CHUNKING = VARIANTS[ARGS.variant]
search.CHUNKS_PATH = OUT / _chunks

import answer as answer_mod  # noqa: E402
import eval_rag  # noqa: E402

answer_mod.HOLD_TOP1 = None
answer_mod.EXPAND_NEIGHBORS = False
RUNS = 5
K = 5


def retrieval(item):
    hits = search.retrieve(item["question"], K)
    pages = [h["page"] for h in hits]
    out = {"pages": pages, "scores": [h["score"] for h in hits], "chunk_ids": [h["chunk_id"] for h in hits]}
    for name, gold in (("strict", set(item["gold_pages"])), ("lenient", set(item["gold_pages"]) | set(item["other_pages"]))):
        first = next((i for i, p in enumerate(pages, 1) if p in gold), None)
        out[name] = {"recall": len(gold & set(pages)) / len(gold) if name == "strict" else int(first is not None),
                     "rr": 1 / first if first else 0.0, "first_rank": first}
    return out


def summarize(rows):
    m = lambda xs: round(statistics.mean(xs), 3)
    sd = lambda xs: round(statistics.pstdev(xs), 3) if len(xs) > 1 else 0.0
    faith_run, ans_run = [], []
    for k in range(RUNS):
        sc = [r["runs"][k]["judge"]["score"] for r in rows if r["runs"][k]["judge"]]
        faith_run.append(statistics.mean(sc))
        ans_run.append(sum(r["runs"][k]["status"] == "answered" for r in rows) / len(rows))
    scores = [run["judge"]["score"] for r in rows for run in r["runs"] if run["judge"]]
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    return {
        "n": len(rows),
        "recall@5": m([r["retrieval"]["strict"]["recall"] for r in rows]),
        "mrr": m([r["retrieval"]["strict"]["rr"] for r in rows]),
        "recall@5_lenient": m([r["retrieval"]["lenient"]["recall"] for r in rows]),
        "mrr_lenient": m([r["retrieval"]["lenient"]["rr"] for r in rows]),
        "faith_mean": m(faith_run), "faith_sd": sd(faith_run),
        "faith_dist": {s: scores.count(s) for s in (0, 1, 2)},
        "answered_rate": m(ans_run), "answered_sd": sd(ans_run),
        "wrong_hold": sum(run["status"] == "held" for r in rows for run in r["runs"]),
        "unstable": [r["id"] for r in rows
                     if len({(x["status"], x["judge"]["score"] if x["judge"] else None) for x in r["runs"]}) > 1],
        "by_type": {t: {"n": len(rs), "recall@5": m([r["retrieval"]["strict"]["recall"] for r in rs]),
                        "mrr": m([r["retrieval"]["strict"]["rr"] for r in rs]),
                        "answered": m([x["status"] == "answered" for r in rs for x in r["runs"]]),
                        "faith": m([x["judge"]["score"] for r in rs for x in r["runs"] if x["judge"]] or [0])}
                    for t, rs in sorted(by_type.items())},
    }


def main():
    items = json.loads((OUT / "eval_set.json").read_text(encoding="utf-8"))
    rows = []
    for it in items:  # 검색은 결정적 → 1회, 순차 (리랭커·임베딩 모델 공유)
        rows.append({**it, "retrieval": retrieval(it)})
    with ThreadPoolExecutor(max_workers=10) as ex:
        runs = list(ex.map(lambda a: eval_rag.one_run(a[0]), [(it, k) for it in items for k in range(RUNS)]))
    for i, r in enumerate(rows):
        r["runs"] = runs[i * RUNS:(i + 1) * RUNS]
        t = r["retrieval"]
        print(f'{r["id"]} gold={r["gold_pages"]}+{r["other_pages"]} top5={t["pages"]} rr={t["strict"]["rr"]:.2f}'
              f' status={[x["status"][0] for x in r["runs"]]} judge={[x["judge"]["score"] if x["judge"] else "-" for x in r["runs"]]}')
    summary = summarize(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    out = {"label": ARGS.variant, "chunking": CHUNKING, "runs": RUNS, "k": K, "threshold": answer_mod.SCORE_THRESHOLD,
           "hold_top1": answer_mod.HOLD_TOP1, "expand": answer_mod.EXPAND_NEIGHBORS,
           "answer_model": answer_mod.MODEL, "judge_model": eval_rag.MODEL,
           "corpus": json.loads((OUT / "pages.json").read_text()),
           "n_rag_chunks": sum(1 for _ in search.CHUNKS_PATH.open()), "summary": summary, "rows": rows}
    path = OUT / f"results_{ARGS.variant}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
