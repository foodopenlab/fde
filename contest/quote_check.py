"""v13 위험 문항 찾기: Haiku 인용을 후보 순서를 뒤집어 한 번 더 받아, 첫 인용과 다른 곳을 가리키는 문항을 고른다.

- 첫 인용: llm_quote.json (v11/v13이 쓰는 것, 후보는 v7 순위순)
- 두 번째 인용: 같은 후보 10개를 역순으로 보여 줌 → llm_quote_rev.json
- 두 인용을 v13 방식으로 원문에서 찾아 500자 창을 만들고, 두 창의 bigram 겹침이 낮으면 "불일치"
출력: quote_disagree.json (불일치 문항 id, 질문, 두 창)

실행: ../venv/bin/python quote_check.py
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import v10
import v11
import v13
from baseline import TEMPLATE
from v2 import bigrams, norm

HERE = Path(__file__).parent
CACHE_REV = HERE / "llm_quote_rev.json"
OUT = HERE / "quote_disagree.json"
SAME = 0.5     # 두 창의 bigram 겹침이 이보다 낮으면 불일치


def rev_quotes(chunks, full, qs, res):
    cache = json.loads(CACHE_REV.read_text(encoding="utf-8")) if CACHE_REV.exists() else {}
    todo = [(q, r) for q, r in zip(qs, res) if q not in cache]

    def ask(t):
        q, r = t
        idx = list(reversed(r["top10"][:v11.DEPTH]))
        out = v11._ask(q, [full[i] for i in idx])
        pid = out.get("passage_id", 0)
        out["passage_id"] = len(idx) - pid + 1 if 1 <= pid <= len(idx) else 0   # 원래 순서 번호로 되돌림
        return out

    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for (q, _), o in zip(todo, ex.map(ask, todo)):
                cache[q] = o
        CACHE_REV.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"역순 인용 {len(todo)}건 새로 호출")
    return [cache[q] for q in qs]


def overlap(a, b):
    ga, gb = bigrams(norm(a)), bigrams(norm(b))
    return sum((ga & gb).values()) / max(1, min(sum(ga.values()), sum(gb.values())))


def main():
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = v13.Locator()
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    res = json.loads(v11.CONTEST_SAVE.read_text(encoding="utf-8"))
    q1 = v11.get_quotes(chunks, full, qs, res)
    q2 = rev_quotes(chunks, full, qs, res)
    dis = []
    for t, r, a, b in zip(tq, res, q1, q2):
        wa = v13.compose(loc, chunks, r, a)[0][0]
        wb = v13.compose(loc, chunks, r, b)[0][0]
        if overlap(wa, wb) < SAME:
            dis.append({"id": t["id"], "question": t["question"], "quote1": a["quote"], "quote2": b["quote"],
                        "window1": wa, "window2": wb})
    OUT.write_text(json.dumps(dis, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"두 인용이 다른 곳을 가리킨 문항 {len(dis)}/{len(tq)} → {OUT.name}")


if __name__ == "__main__":
    main()
