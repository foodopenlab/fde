"""대회 제출 v17 = Haiku 인용 5회 다수결 + 2위 채우기(A)

v15a(후보 20개)와 v16b(후보 7개)가 모두 Hit@1 0.936으로 v13(0.956)보다 5문항 낮았다. 후보 수와 무관하게
Haiku에게 새로 물을 때마다 ±5문항 정도 흔들리는 것으로 보고, 이미 받아 둔 인용 5개로 다수결한다(추가 API 호출 없음).

인용 5개(문항마다): ① v13 원래(후보 10) ② 후보 10 역순 ③ 후보 7 ④ 후보 20 ⑤ 후보 20 역순
- 각 인용으로 v13 방식의 500자 창을 만든다.
- 창마다 "다른 창과 겹침(bigram) ≥ 0.5"인 창의 수를 표로 삼아 가장 많은 창을 1위로 (동률이면 ① 우선).
- 2위: 1위와 겹치지 않는 창 중 표가 가장 많은 창. 없으면 1위 인용을 뒤쪽에 둔 앞 문맥 창(v16a와 같음).
- 3~5위: v13 순서의 청크(앞 passage와 거의 같은 것은 뺌).

출력: submission_v17.json
실행: ../venv/bin/python v17.py
"""
import json
from pathlib import Path

import quote_check
import v10
import v11
import v13
from baseline import TEMPLATE
from v15 import ALT_LEAD, RES20, near_dup, write

HERE = Path(__file__).parent


def main():
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = v13.Locator()
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    res10 = json.loads(v11.CONTEST_SAVE.read_text(encoding="utf-8"))
    res20 = [{"top": r["top"], "top10": r["top20"], "rider": r["rider"]}
             for r in json.loads(RES20.read_text(encoding="utf-8"))]

    samples = []                                              # (DEPTH, 결과 목록, 인용 목록)
    v11.DEPTH = 10
    samples.append((10, res10, v11.get_quotes(chunks, full, qs, res10)))
    quote_check.CACHE_REV = HERE / "llm_quote_rev.json"
    samples.append((10, res10, quote_check.rev_quotes(chunks, full, qs, res10)))
    v11.DEPTH = 7
    samples.append((7, res10, v11.get_quotes(chunks, full, qs, res10)))
    v11.DEPTH = 20
    samples.append((20, res20, v11.get_quotes(chunks, full, qs, res20)))
    quote_check.CACHE_REV = HERE / "llm_quote_rev20.json"
    samples.append((20, res20, quote_check.rev_quotes(chunks, full, qs, res20)))

    tops, agree_hist, changed = [], {}, 0
    v13top1 = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v13.json").read_text(encoding="utf-8"))["results"]}
    for k, t in enumerate(tq):
        wins = []
        for depth, res, quotes in samples:
            v11.DEPTH = depth
            wins.append(v13.compose(loc, chunks, res[k], quotes[k])[0])
        votes = [sum(quote_check.overlap(w[0], o[0]) >= quote_check.SAME for o in wins) for w in wins]
        best = max(range(len(wins)), key=lambda j: (votes[j], -j))
        agree_hist[votes[best]] = agree_hist.get(votes[best], 0) + 1
        first = wins[best]
        others = [j for j in range(len(wins)) if quote_check.overlap(wins[j][0], first[0]) < quote_check.SAME]
        v11.DEPTH = samples[best][0]
        if others:
            second = wins[max(others, key=lambda j: (votes[j], -j))]
        else:
            v13.LEAD = ALT_LEAD
            second = v13.compose(loc, chunks, samples[best][1][k], samples[best][2][k])[0]
            v13.LEAD = 0.3
        out = [first]
        if not near_dup(second[0], [first[0]]):
            out.append(second)
        v11.DEPTH = 10
        for i in v11.final_top(chunks, res10[k], samples[0][2][k], "top1", k=10):
            if len(out) == v11.TOP_K:
                break
            tx = (chunks[i]["text"], chunks[i]["section"])
            if not near_dup(tx[0], [o[0] for o in out]):
                out.append(tx)
        tops.append(out)
        changed += quote_check.overlap(v13top1[t["id"]], first[0]) < quote_check.SAME

    write(HERE / "submission_v17.json", tq, tops)
    print("1위 창의 지지 표 수(5개 중) 분포:", dict(sorted(agree_hist.items())))
    print(f"v13 대비 1위 내용이 크게 바뀐 문항 {changed}/{len(tq)}")


if __name__ == "__main__":
    main()
