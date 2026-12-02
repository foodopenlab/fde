"""가채점: v19(실제 Hit@1 0.972)의 Sonnet 근거 인용을 정답으로 놓고 공식 방식(bigram coverage ≥ 0.7)으로 채점

- 정답: llm_quote_sonnet20.json의 quote에 그 앞 문맥 B(80)자를 더한 것 (v19 1위 창 안에서)
- 실제 점수와의 상관 0.825 (12개 제출 기준). 0.02 미만 차이는 오차로 본다
- 한계: v19가 틀린 약 7문항은 가채점 정답도 틀림 → "v19와 얼마나 같은가"를 잰다 (v19 자신은 거의 1.0)
- 특약 구간 확인은 하지 않음 (제출 파일에는 구간 정보가 없으므로)

사용: from pseudo_eval import pseudo_score; pseudo_score(contexts_by_id) → (MRR, Hit@1, Hit@5)
실행: ../venv/bin/python pseudo_eval.py   → 지금까지 제출한 파일들의 가채점 vs 실제 점수
"""
import json
from pathlib import Path

from baseline import TEMPLATE
from v2 import bigrams, norm

HERE = Path(__file__).parent
TQ = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
GOLD = json.loads((HERE / "llm_quote_sonnet20.json").read_text(encoding="utf-8"))
B = 80   # 정답을 인용 앞 문맥 80자까지 넓힘: 실제 점수와 상관이 가장 높았음(0.825, B=0은 0.780)


def _extended_gold():
    """v19 1위 창 안에서 Sonnet 인용 위치를 찾아, 인용 앞 B자 + 인용을 정답 문장으로"""
    import re
    import unicodedata
    v19 = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v19.json").read_text(encoding="utf-8"))["results"]}
    out = {}
    for t in TQ:
        w, q = v19[t["id"]], norm(GOLD[t["question"]]["quote"])
        cs, idx = [], []
        for i, c in enumerate(w):
            for nc in re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", c)):
                cs.append(nc)
                idx.append(i)
        j = "".join(cs).find(q) if q else -1
        s, e = (idx[j], idx[j + len(q) - 1] + 1) if j >= 0 else (0, len(w))
        out[t["id"]] = bigrams(norm(w[max(0, s - B):e]))
    return out


GOLD_G = _extended_gold()

REAL = {  # 실제 리더보드 점수 (MRR, Hit@1, Hit@5)
    "v13": (0.9707, 0.956, 0.992), "v14": (0.9707, 0.956, 0.992), "v15a": (0.9563, 0.936, 0.992),
    "v16a": (0.9715, 0.956, 0.992), "v16b": (0.9570, 0.936, 0.992), "v17": (0.9715, 0.956, 0.992),
    "v18": (0.9790, 0.968, 0.992), "v19": (0.9823, 0.972, 0.996), "v20": (0.9733, 0.952, 0.996),
    "v21": (0.9823, 0.972, 0.996), "v22a": (0.9670, 0.944, 0.996), "v22b": (0.9807, 0.968, 0.996),
}


def hit(qid, text):
    G = GOLD_G[qid]
    n = sum(G.values())
    return n > 0 and sum((G & bigrams(norm(text))).values()) / n >= 0.7


def pseudo_score(contexts_by_id):
    mrr = h1 = h5 = 0
    for t in TQ:
        p = next((k for k, c in enumerate(contexts_by_id[t["id"]][:5]) if hit(t["id"], c)), None)
        if p is not None:
            mrr += 1 / (p + 1); h5 += 1; h1 += p == 0
    n = len(TQ)
    return mrr / n, h1 / n, h5 / n


def load(name):
    return {r["id"]: r["contexts"] for r in json.loads((HERE / f"submission_{name}.json").read_text(encoding="utf-8"))["results"]}


if __name__ == "__main__":
    rows = []
    for name, real in REAL.items():
        m, a, b = pseudo_score(load(name))
        rows.append((name, m, a, real[0], real[1]))
        print(f"{name:5s} 가채점 MRR {m:.4f} H@1 {a:.3f} | 실제 MRR {real[0]:.4f} H@1 {real[1]:.3f}")
    import statistics
    xs, ys = [r[1] for r in rows], [r[3] for r in rows]
    print(f"가채점 MRR과 실제 MRR의 상관계수 {statistics.correlation(xs, ys):.3f}")
