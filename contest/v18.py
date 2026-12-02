"""대회 제출 v18 = v16a/v17 구조 + 인용 단계만 Sonnet 5.5 (사용자 허락, 2026-12-02)

Haiku 5.5 인용은 5회 다수결(v17)까지 해도 0.9715에서 멈췄다. 남은 실패는 Haiku가 일관되게 틀리는 판단 문제로 보고,
근거 문장 인용만 claude-sonnet-5-5로 바꾼다(프롬프트·후보 10개·스키마는 v11과 같음, 결과는 llm_quote_sonnet.json 캐시).
- 1위: Sonnet 인용 위치의 500자 창 (v13 방식)
- 2위: Haiku 다수결(v17) 1위 창이 Sonnet과 다르면 그 창, 같으면 Sonnet 인용의 앞 문맥 창 (v16a 방식)
- 3~5위: v13 순서의 청크 (앞 passage와 거의 같은 것은 뺌)
거절(refusal) 대비로 서버 측 fallbacks("default")를 켠다.

출력: submission_v18.json
실행: ../venv/bin/python v18.py
"""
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
from v15 import ALT_LEAD, near_dup, write

load_dotenv(Path(__file__).parent.parent / ".env")

MODEL = "claude-sonnet-5-5"          # 인용 단계 전용 (사용자 허락). 다른 단계는 Haiku 5.5
HERE = Path(__file__).parent
CACHE = HERE / "llm_quote_sonnet.json"
PRICE_IN, PRICE_OUT = 2.0, 10.0      # $/1M tokens

client = anthropic.Anthropic()
usage = {"in": 0, "out": 0, "refusal": 0, "fallback": 0}


def ask(question, passages):
    body = "\n\n".join(f'<passage id="{k + 1}">\n{p}\n</passage>' for k, p in enumerate(passages))
    for _ in range(3):
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=v11.SYSTEM,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": v11.SCHEMA}},
            messages=[{"role": "user", "content": f"<question>{question}</question>\n\n{body}"}],
        )
        usage["in"] += resp.usage.input_tokens
        usage["out"] += resp.usage.output_tokens
        if any(b.type == "fallback" for b in resp.content):
            usage["fallback"] += 1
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
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = v13.Locator()
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    res = json.loads(v11.CONTEST_SAVE.read_text(encoding="utf-8"))
    v11.DEPTH = 10
    hq = v11.get_quotes(chunks, full, qs, res)                       # Haiku 인용 (실패 시 대체용)

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    todo = [k for k, q in enumerate(qs) if q not in cache]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            outs = ex.map(lambda k: ask(qs[k], [full[i] for i in res[k]["top10"][:10]]), todo)
            for k, o in zip(todo, outs):
                if o:
                    cache[qs[k]] = o
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        cost = usage["in"] / 1e6 * PRICE_IN + usage["out"] / 1e6 * PRICE_OUT
        print(f"Sonnet 인용 {len(todo)}건 호출: 입력 {usage['in']:,} / 출력 {usage['out']:,} 토큰, 약 ${cost:.2f}, "
              f"거절 {usage['refusal']}, 대체모델 처리 {usage['fallback']}, 실패(Haiku로 대체) {len(todo) - sum(qs[k] in cache for k in todo)}")
    sq = [cache.get(q) or h for q, h in zip(qs, hq)]

    v17 = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v17.json").read_text(encoding="utf-8"))["results"]}
    v13top1 = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v13.json").read_text(encoding="utf-8"))["results"]}
    tops, n_alt, changed = [], 0, 0
    for t, r, qt in zip(tq, res, sq):
        first = v13.compose(loc, chunks, r, qt)[0]
        hv = v17[t["id"]]
        if quote_check.overlap(first[0], hv) < quote_check.SAME:
            second = (hv, first[1])
        else:
            v13.LEAD = ALT_LEAD
            second = v13.compose(loc, chunks, r, qt)[0]
            v13.LEAD = 0.3
            n_alt += 1
        out = [first]
        if not near_dup(second[0], [first[0]]):
            out.append(second)
        for i in v11.final_top(chunks, r, qt, "top1", k=10):
            if len(out) == v11.TOP_K:
                break
            tx = (chunks[i]["text"], chunks[i]["section"])
            if not near_dup(tx[0], [o[0] for o in out]):
                out.append(tx)
        tops.append(out)
        changed += quote_check.overlap(v13top1[t["id"]], first[0]) < quote_check.SAME
    write(HERE / "submission_v18.json", tq, tops)
    print(f"v13 대비 1위 내용이 크게 바뀐 문항 {changed}/{len(tq)}, 2위가 Haiku 다수결 창인 문항 {len(tq) - n_alt}")


if __name__ == "__main__":
    main()
