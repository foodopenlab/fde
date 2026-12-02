"""대회 제출 v16 — v15a(후보 20개, 0.9563 < v13 0.9707) 결과를 보고 v13 기준으로 다시 나눈 두 실험

- v16a = v13 + A: 1위는 v13과 같고, 2위를 다른 후보 위치로 (역순 인용 위치가 다르면 그곳, 같으면 앞 문맥을 더 담은 창)
         → A의 효과만 측정
- v16b = Haiku 후보 7개: 후보가 많을수록 Haiku가 비슷한 조항 사이에서 헷갈렸으므로(10→20에서 Hit@1 -5문항),
         10→7로 줄였을 때를 측정. 나머지는 v13과 같다.

출력: submission_v16a.json, submission_v16b.json
실행: ../venv/bin/python v16.py
"""
import json
from pathlib import Path

import quote_check
import v10
import v11
import v13
from baseline import TEMPLATE
from v15 import ALT_LEAD, near_dup, write

HERE = Path(__file__).parent


def with_second(loc, chunks, r, a, b):
    first = v13.compose(loc, chunks, r, a)
    w2 = v13.compose(loc, chunks, r, b)[0]
    if quote_check.overlap(first[0][0], w2[0]) < quote_check.SAME:
        second = w2
    else:
        v13.LEAD = ALT_LEAD
        second = v13.compose(loc, chunks, r, a)[0]
        v13.LEAD = 0.3
    out = [first[0]]
    if not near_dup(second[0], [out[0][0]]):
        out.append(second)
    rest = v11.final_top(chunks, r, a, "top1", k=v11.DEPTH)
    for t, s in [(chunks[i]["text"], chunks[i]["section"]) for i in rest]:
        if len(out) == v11.TOP_K:
            break
        if not near_dup(t, [o[0] for o in out]):
            out.append((t, s))
    return out


def main():
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = v13.Locator()
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    res = json.loads(v11.CONTEST_SAVE.read_text(encoding="utf-8"))

    # v16a: v13 + A (후보 10개, 기존 캐시만 사용)
    v11.DEPTH = 10
    q1 = v11.get_quotes(chunks, full, qs, res)
    q2 = quote_check.rev_quotes(chunks, full, qs, res)          # llm_quote_rev.json (후보 10개 역순)
    tops = [with_second(loc, chunks, r, a, b) for r, a, b in zip(res, q1, q2)]
    v13top1 = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v13.json").read_text(encoding="utf-8"))["results"]}
    sub = write(HERE / "submission_v16a.json", tq, tops)
    print(f"  1위가 v13과 같은 문항 {sum(v13top1[r['id']] == r['contexts'][0] for r in sub['results'])}/{len(tq)}")

    # v16b: 후보 7개
    v11.DEPTH = 7
    q7 = v11.get_quotes(chunks, full, qs, res)
    tops7 = [v13.compose(loc, chunks, r, qt) for r, qt in zip(res, q7)]
    sub7 = write(HERE / "submission_v16b.json", tq, tops7)
    print(f"  v13 대비 1위 내용이 크게 바뀐 문항(겹침 0.5 미만) "
          f"{sum(quote_check.overlap(v13top1[r['id']], r['contexts'][0]) < 0.5 for r in sub7['results'])}/{len(tq)}")


if __name__ == "__main__":
    main()
