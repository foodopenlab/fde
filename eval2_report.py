"""평가 v2 리포트 데이터: eval2/results_<variant>.json (baseline, hang) → eval2/report/data.json
(페이지 eval2/report/index.html이 fetch)
실행: ./venv/bin/python eval2_report.py
"""
import json
from pathlib import Path

OUT = Path(__file__).parent / "eval2"
VARIANTS = ["baseline", "hang"]
qgen = [json.loads(l) for l in (OUT / "qgen_chunks.jsonl").open(encoding="utf-8")]


def export(R):
    rows = []
    for r in R["rows"]:
        t = r["retrieval"]
        rows.append({
            "id": r["id"], "q": r["question"], "type": r["question_type"], "gold": r["gold_pages"], "other": r["other_pages"],
            "clause": r["gold_clause"], "contract": r["contract"], "ref": r["reference_answer"], "quote": r["evidence_quote"],
            "pages": t["pages"], "scores": t["scores"], "rr": t["strict"]["rr"], "hitL": t["lenient"]["recall"],
            "runs": [{"s": x["status"], "a": x["answer"], "hr": x["hold_reason"],
                      "f": x["judge"]["score"] if x["judge"] else None, "fr": x["judge"]["reason"] if x["judge"] else "",
                      "c": x["correct"]["score"], "cr": x["correct"]["reason"]} for x in r["runs"]],
        })
    return {"label": R["label"], "chunking": R.get("chunking", "조 단위 → 200자/40 고정 길이"),
            "n_rag": R["n_rag_chunks"], "summary": R["summary"], "rows": rows}


R0 = json.loads((OUT / "results_baseline.json").read_text(encoding="utf-8"))
data = {"runs": R0["runs"], "threshold": R0["threshold"], "model": R0["answer_model"],
        "pages": R0["corpus"]["pages"], "seed": R0["corpus"]["seed"],
        "n_leaf": len(qgen), "n_leaf_ok": sum(c["eligible"] for c in qgen),
        "versions": [export(json.loads((OUT / f"results_{v}.json").read_text(encoding="utf-8"))) for v in VARIANTS]}
(OUT / "report" / "data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
print("저장:", OUT / "report" / "data.json")
