"""대회 제출 v19 = Sonnet 5.5 인용(후보 20개) + Sonnet 차선 인용을 2위로 (인용 단계만 Sonnet, 사용자 허락)

리더보드 비교(2026-12-02): 3위 팀은 Hit@1·Hit@5가 우리(v18)와 같은데 MRR이 높다 → 1위를 놓친 문항에서
정답이 2위에 더 자주 있음. 1위 팀·5위 팀은 Hit@5 1.000 → 정답을 모두 5위 안에 넣을 수 있음.
- 후보 20개(v7_contest_results20.json): v18(후보 10개)에서 정답이 후보 밖이던 문항을 노림
- 한 번의 호출로 최선 인용(quote)과 다른 위치의 차선 인용(alt_quote)을 함께 받음 → llm_quote_sonnet20.json
1위: quote 위치 창 / 2위: alt_quote 위치 창 / 3위: v18 1위(다르면) / 4~5위: 리랭커 순서 청크
(같은 내용의 passage는 뺌. alt_quote가 없거나 1위와 겹치면 v18의 2위 방식으로 채움)

출력: submission_v19.json
실행: ../venv/bin/python v19.py [--one]   (--one: 한 문항만 호출해 확인)
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import load_dotenv

import quote_check
import v10
import v11
import v13
from baseline import TEMPLATE
from v15 import ALT_LEAD, RES20, near_dup, write

load_dotenv(Path(__file__).parent.parent / ".env")

MODEL = "claude-sonnet-5-5"          # 인용 단계 전용 (사용자 허락). 다른 단계는 Haiku 5.5
HERE = Path(__file__).parent
CACHE = HERE / "llm_quote_sonnet20.json"
PRICE_IN, PRICE_OUT = 2.0, 10.0
DEPTH = 20

SYSTEM = v11.SYSTEM.replace(
    "답이 되는 문장이 없으면 quote를 빈 문자열로 둔다.",
    "답이 되는 문장이 없으면 quote를 빈 문자열로 둔다.\n\n"
    "alt_quote에는 quote와 다른 위치(다른 조·항이나 다른 구간)에 있으면서 두 번째로 유력한 근거 문장을 글자 그대로 넣으세요.\n"
    "특약마다 반복되는 같은 문장이나 quote와 같은 조항의 다른 표현은 피하고, 마땅한 것이 없으면 빈 문자열로 둡니다.")
SCHEMA = {
    "type": "object",
    "properties": {"passage_id": {"type": "integer"}, "quote": {"type": "string"},
                   "alt_passage_id": {"type": "integer"}, "alt_quote": {"type": "string"}},
    "required": ["passage_id", "quote", "alt_passage_id", "alt_quote"],
    "additionalProperties": False,
}
client = anthropic.Anthropic()
usage = {"in": 0, "out": 0, "refusal": 0, "fallback": 0}


def ask(question, passages):
    body = "\n\n".join(f'<passage id="{k + 1}">\n{p}\n</passage>' for k, p in enumerate(passages))
    for _ in range(3):
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": f"<question>{question}</question>\n\n{body}"}],
        )
        usage["in"] += resp.usage.input_tokens
        usage["out"] += resp.usage.output_tokens
        usage["fallback"] += any(b.type == "fallback" for b in resp.content)
        if resp.stop_reason == "refusal":
            usage["refusal"] += 1
            break
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true")
    args = ap.parse_args()
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = v13.Locator()
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    res = [{"top": r["top"], "top10": r["top20"], "rider": r["rider"]}
           for r in json.loads(RES20.read_text(encoding="utf-8"))]

    if args.one:
        k = [t["id"] for t in tq].index("q191")
        print(ask(qs[k], [full[i] for i in res[k]["top10"][:DEPTH]]), usage)
        return

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    todo = [k for k, q in enumerate(qs) if q not in cache]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            outs = ex.map(lambda k: ask(qs[k], [full[i] for i in res[k]["top10"][:DEPTH]]), todo)
            for k, o in zip(todo, outs):
                if o:
                    cache[qs[k]] = o
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        cost = usage["in"] / 1e6 * PRICE_IN + usage["out"] / 1e6 * PRICE_OUT
        print(f"Sonnet 인용(후보 20) {len(todo)}건: 입력 {usage['in']:,} / 출력 {usage['out']:,} 토큰, 약 ${cost:.2f}, "
              f"거절 {usage['refusal']}, 대체모델 {usage['fallback']}, 실패 {len(todo) - sum(qs[k] in cache for k in todo)}")

    v18 = {r["id"]: r["contexts"] for r in json.loads((HERE / "submission_v18.json").read_text(encoding="utf-8"))["results"]}
    v11.DEPTH = DEPTH
    tops, stats = [], {"alt": 0, "v18_2nd": 0, "v18_top1_3rd": 0, "changed": 0}
    for t, r, q in zip(tq, res, qs):
        o = cache.get(q)
        prev = v18[t["id"]]
        if not o:
            tops.append([(c, "") for c in prev])
            continue
        first = v13.compose(loc, chunks, r, {"passage_id": o["passage_id"], "quote": o["quote"]})[0]
        out = [first]
        alt = None
        if o.get("alt_quote", "").strip():
            alt = v13.compose(loc, chunks, r, {"passage_id": o["alt_passage_id"], "quote": o["alt_quote"]})[0]
            if quote_check.overlap(alt[0], first[0]) >= quote_check.SAME:
                alt = None
        if alt:
            stats["alt"] += 1
        else:                                            # v18의 2위 방식: v18 2위 passage
            alt = (prev[1], "")
            stats["v18_2nd"] += 1
        if not near_dup(alt[0], [x[0] for x in out]):
            out.append(alt)
        if quote_check.overlap(prev[0], first[0]) < quote_check.SAME:
            stats["changed"] += 1
            if not near_dup(prev[0], [x[0] for x in out]):
                out.append((prev[0], ""))
                stats["v18_top1_3rd"] += 1
        for i in v11.final_top(chunks, r, o, "top1", k=DEPTH):
            if len(out) == v11.TOP_K:
                break
            tx = (chunks[i]["text"], chunks[i]["section"])
            if not near_dup(tx[0], [x[0] for x in out]):
                out.append(tx)
        tops.append(out[:v11.TOP_K])
    write(HERE / "submission_v19.json", tq, tops)
    print(f"v18 대비 1위가 크게 바뀐 문항 {stats['changed']} (그중 v18 1위를 3위에 넣은 문항 {stats['v18_top1_3rd']}), "
          f"2위: Sonnet 차선 인용 {stats['alt']} / v18 2위 {stats['v18_2nd']}")


if __name__ == "__main__":
    main()
