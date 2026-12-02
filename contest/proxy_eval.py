"""대리 평가 (공식 채점 방식 재현)

- 평가셋: eval2 40문항(../eval2/eval_set.json) + 약관 전체 100문항(proxy_set.json) + 실제 대회 질문 40문항(real_dev.json)
- hit: 정답 근거의 bigram 중 passage에 있는 비율(중복 개수 반영) ≥ 0.7 (NFKC·공백·문장부호 제거 후)
- 특약 이름 질문(rider): 그 특약 구간의 passage만 정답으로 인정 (대회 규칙)
- 지표: MRR@5, Hit@1, Hit@5

사용: from proxy_eval import load_sets, score
      results = run(questions) → [[(text, section), ...5], ...]
"""
import json
from pathlib import Path

from v2 import bigrams, norm

HERE = Path(__file__).parent
EVAL2 = HERE.parent / "eval2" / "eval_set.json"
PROXY = HERE / "proxy_set.json"
REAL = HERE / "real_dev.json"       # 실제 대회 질문 40문항 (build_real_dev.py)


def load_sets():
    e2 = [{"id": e["id"], "question": e["question"], "evidence_quote": e["evidence_quote"], "rider": None}
          for e in json.loads(EVAL2.read_text(encoding="utf-8")) if e.get("in_policy") and e.get("evidence_quote")]
    px = json.loads(PROXY.read_text(encoding="utf-8"))
    sets = {"eval2(40)": e2, "proxy(100)": px}
    if REAL.exists():
        sets["real(40)"] = json.loads(REAL.read_text(encoding="utf-8"))
    return sets


def is_hit(text, section, item):
    if item.get("rider") and section != item["rider"]:
        return False
    G = bigrams(norm(item["evidence_quote"]))
    n = sum(G.values())
    return n > 0 and sum((G & bigrams(norm(text))).values()) / n >= 0.7


def metrics(items, tops):
    mrr = h1 = h5 = 0
    for it, top in zip(items, tops):
        p = next((k for k, (t, s) in enumerate(top) if is_hit(t, s, it)), None)
        if p is not None:
            mrr += 1 / (p + 1); h5 += 1; h1 += p == 0
    n = len(items)
    return mrr / n, h1 / n, h5 / n


def evaluate(run, label=""):
    """run(questions) → 질문별 [(text, section)] Top-5. 셋별·전체 지표를 출력하고 전체 MRR을 돌려준다."""
    sets = load_sets()
    allq = [it for s in sets.values() for it in s]
    tops = run([it["question"] for it in allq])
    out, k = {}, 0
    for name, s in sets.items():
        out[name] = metrics(s, tops[k:k + len(s)])
        k += len(s)
    out[f"전체({len(allq)})"] = metrics(allq, tops)
    print(f"[{label}] " + " | ".join(f"{n} MRR {m:.3f} H@1 {a:.3f} H@5 {b:.3f}" for n, (m, a, b) in out.items()))
    return out
