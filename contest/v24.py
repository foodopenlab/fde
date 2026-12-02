"""대회 제출 v24 = v19와 같고 Sonnet 5.5 인용의 effort만 medium → high

v19(0.9823)와 3위(0.9867)의 차이는 Hit@1 2문항. 인용 판단을 더 깊게 하면 남은 실패 일부를 고칠 수 있는지 본다.
후보 20개·차선 인용·passage 구성·2~3위 대체값(v18)은 v19와 같다. 캐시는 llm_quote_sonnet20_high.json (v19 캐시와 분리).

출력: submission_v24.json
실행: ../venv/bin/python v24.py
"""
import json
from pathlib import Path

import v15
import v19

HERE = Path(__file__).parent
EFFORT = "high"


def ask_high(question, passages):
    body = "\n\n".join(f'<passage id="{k + 1}">\n{p}\n</passage>' for k, p in enumerate(passages))
    for _ in range(3):
        resp = v19.client.beta.messages.create(
            model=v19.MODEL, max_tokens=16000, system=v19.SYSTEM,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": v19.SCHEMA}},
            messages=[{"role": "user", "content": f"<question>{question}</question>\n\n{body}"}],
        )
        v19.usage["in"] += resp.usage.input_tokens
        v19.usage["out"] += resp.usage.output_tokens
        v19.usage["fallback"] += any(b.type == "fallback" for b in resp.content)
        if resp.stop_reason == "refusal":
            v19.usage["refusal"] += 1
            break
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
    return None


if __name__ == "__main__":
    v19.ask = ask_high
    v19.CACHE = HERE / "llm_quote_sonnet20_high.json"
    v19.write = lambda path, tq, tops: v15.write(HERE / "submission_v24.json", tq, tops)
    v19.main.__globals__["argparse"].ArgumentParser.parse_args = lambda self, *a, **k: type("A", (), {"one": False})()
    v19.main()
    a = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v19.json").read_text(encoding="utf-8"))["results"]}
    b = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v24.json").read_text(encoding="utf-8"))["results"]}
    import quote_check
    print(f"v19 대비 1위 내용이 크게 바뀐 문항 {sum(quote_check.overlap(a[k], b[k]) < 0.5 for k in a)}/{len(a)}")
