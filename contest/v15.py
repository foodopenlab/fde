"""대회 제출 v15 = v13 + (C) Haiku 후보 20개 [+ (A) 2위를 다른 후보 위치로]

v14 결과(v13과 세 지표 모두 동일)로, v13이 놓친 문항은 Haiku 인용이 두 번 다 같은 곳을 가리키며 틀리는 문항으로 보인다.
- C: 정답이 Haiku가 보는 후보 밖에 있을 가능성 → 후보를 상위 10개에서 20개로 (save_top20.py 결과 사용)
- A: 1위가 틀렸을 때 정답이 2위에 오도록 → 2위 passage를
     · 역순 인용이 다른 곳을 가리키면 그 위치의 500자,
     · 같은 곳이면 같은 인용을 passage 뒤쪽(LEAD 0.8)에 두어 앞 문맥을 더 담은 500자
  3~5위는 v15a 순서(앞 passage와 거의 같은 것은 뺌).

출력: submission_v15a.json (C만), submission_v15b.json (C + A)
실행: ../venv/bin/python v15.py
"""
import json
from pathlib import Path

import quote_check
import v10
import v11
import v13
from baseline import TEMPLATE, validate
from v2 import bigrams, norm

HERE = Path(__file__).parent
RES20 = HERE / "v7_contest_results20.json"
ALT_LEAD = 0.8


def near_dup(t, chosen):
    g = bigrams(norm(t))
    n = max(1, sum(g.values()))
    return any(sum((g & bigrams(norm(c))).values()) / n >= 0.9 for c in chosen)


def write(path, tq, tops):
    sub = {"results": [{"id": q["id"], "question": q["question"], "contexts": [t for t, _ in top]}
                       for q, top in zip(tq, tops)]}
    path.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    checks, errs, size, _ = validate(path)
    print(f"{path.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류: ' + '; '.join(errs[:5])}")
    return sub


def main():
    v11.DEPTH = 20
    quote_check.CACHE_REV = HERE / "llm_quote_rev20.json"
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = v13.Locator()
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    res = [{"top": r["top"], "top10": r["top20"], "rider": r["rider"]}       # 이후 코드가 top10 키를 쓰므로 20개를 넣음
           for r in json.loads(RES20.read_text(encoding="utf-8"))]
    q1 = v11.get_quotes(chunks, full, qs, res)
    q2 = quote_check.rev_quotes(chunks, full, qs, res)

    # v15a: C만
    tops_a = [v13.compose(loc, chunks, r, qt) for r, qt in zip(res, q1)]
    old = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v13.json").read_text(encoding="utf-8"))["results"]}
    sub_a = write(HERE / "submission_v15a.json", tq, tops_a)
    print(f"  v13 대비 1위 내용이 크게 바뀐 문항(겹침 0.5 미만) "
          f"{sum(quote_check.overlap(old[r['id']], r['contexts'][0]) < 0.5 for r in sub_a['results'])}/{len(tq)}")

    # v15b: C + A
    tops_b, n_rev, n_alt = [], 0, 0
    for r, a, b, top_a in zip(res, q1, q2, tops_a):
        first = top_a[0]
        w2 = v13.compose(loc, chunks, r, b)[0]
        if quote_check.overlap(first[0], w2[0]) < quote_check.SAME:
            second = w2
            n_rev += 1
        else:
            v13.LEAD = ALT_LEAD
            second = v13.compose(loc, chunks, r, a)[0]
            v13.LEAD = 0.3
            n_alt += 1
        out = [first]
        if not near_dup(second[0], [first[0]]):
            out.append(second)
        rest = v11.final_top(chunks, r, a, "top1", k=v11.DEPTH)
        for t, s in [(chunks[i]["text"], chunks[i]["section"]) for i in rest]:
            if len(out) == v11.TOP_K:
                break
            if not near_dup(t, [o[0] for o in out]):
                out.append((t, s))
        tops_b.append(out)
    write(HERE / "submission_v15b.json", tq, tops_b)
    print(f"  2위: 역순 인용 위치 {n_rev}문항, 앞 문맥 창 {n_alt}문항")


if __name__ == "__main__":
    main()
