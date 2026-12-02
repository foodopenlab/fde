"""v23: Haiku 5.5만으로 v19(Sonnet 인용) 수준에 다가가기 — 가채점(pseudo_eval, v19 기준)으로 비교

- H1: 후보 10개, effort high, 최선 + 차선 인용 (프롬프트·스키마는 v19와 같음)
- H2: 후보 20개를 10개씩 두 조로 나눠 조별 최선 인용을 받고(effort high), 두 조의 최선·차선 passage(최대 4개)로 결승
- 실행마다 흔들리므로 설정마다 2회(run 0, 1) 실행. 캐시: llm_quote_haiku23.json (키 = 설정·회차·질문)
- passage 구성은 v19와 같음: 1위 인용 창 / 2위 차선 인용 창(없으면 리랭커 다음 청크) / 이후 리랭커 순서 청크

실행: ../venv/bin/python v23.py [--write H2:0]   (--write: 그 설정·회차로 submission_v23.json 생성)
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import load_dotenv

import pseudo_eval
import quote_check
import v10
import v11
import v13
import v19
from baseline import TEMPLATE
from v15 import RES20, near_dup, write

load_dotenv(Path(__file__).parent.parent / ".env")

MODEL = "claude-haiku-5-5"
HERE = Path(__file__).parent
CACHE = HERE / "llm_quote_haiku23.json"
client = anthropic.Anthropic()
lock = threading.Lock()


def ask(question, passages, effort="high"):
    body = "\n\n".join(f'<passage id="{k + 1}">\n{p}\n</passage>' for k, p in enumerate(passages))
    for _ in range(3):
        resp = client.messages.create(
            model=MODEL, max_tokens=16000, system=v19.SYSTEM,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": v19.SCHEMA}},
            messages=[{"role": "user", "content": f"<question>{question}</question>\n\n{body}"}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
    return {"passage_id": 0, "quote": "", "alt_passage_id": 0, "alt_quote": ""}


def h1(q, r, full):
    return ask(q, [full[i] for i in r["top20"][:10]])          # passage_id는 top20 기준과 같음 (앞 10개)


def h2(q, r, full):
    ga, gb = r["top20"][:10], r["top20"][10:20]
    oa, ob = ask(q, [full[i] for i in ga]), ask(q, [full[i] for i in gb])
    finals = []                                                 # (top20 안의 위치)
    for o, base in ((oa, 0), (ob, 10)):
        for key in ("passage_id", "alt_passage_id"):
            pid = o.get(key, 0)
            if 1 <= pid <= 10 and base + pid - 1 not in finals:
                finals.append(base + pid - 1)
    if not finals:
        return oa
    of = ask(q, [full[r["top20"][j]] for j in finals])
    for key in ("passage_id", "alt_passage_id"):                # 결승 번호 → top20 번호
        pid = of.get(key, 0)
        of[key] = finals[pid - 1] + 1 if 1 <= pid <= len(finals) else 0
    return of


def build(loc, chunks, r, o):
    first = v13.compose(loc, chunks, r, {"passage_id": o["passage_id"], "quote": o["quote"]})[0]
    out = [first]
    if (o.get("alt_quote") or "").strip():
        alt = v13.compose(loc, chunks, r, {"passage_id": o.get("alt_passage_id", 0), "quote": o["alt_quote"]})[0]
        if quote_check.overlap(alt[0], first[0]) < quote_check.SAME:
            out.append(alt)
    for i in v11.final_top(chunks, r, o, "top1", k=20):
        if len(out) == 5:
            break
        tx = (chunks[i]["text"], chunks[i]["section"])
        if not near_dup(tx[0], [x[0] for x in out]):
            out.append(tx)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", default="")
    args = ap.parse_args()
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = v13.Locator()
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    res = json.loads(RES20.read_text(encoding="utf-8"))
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    configs = {"H1": h1, "H2": h2}
    runs = [(c, k) for c in configs for k in (0, 1)]
    if args.write:
        c, k = args.write.split(":")
        runs = [(c, int(k))]

    for cfg, run in runs:
        todo = [j for j, t in enumerate(tq) if f"{cfg}|{run}|{t['question']}" not in cache]
        if todo:
            def work(j):
                o = configs[cfg](tq[j]["question"], res[j], full)
                with lock:
                    cache[f"{cfg}|{run}|{tq[j]['question']}"] = o
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(work, todo))
            CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        v11.DEPTH = 20
        tops = [build(loc, chunks, {"top": r["top"], "top10": r["top20"], "rider": r["rider"]},
                      cache[f"{cfg}|{run}|{t['question']}"]) for t, r in zip(tq, res)]
        m, a, b = pseudo_eval.pseudo_score({t["id"]: [x for x, _ in top] for t, top in zip(tq, tops)})
        print(f"{cfg} run{run}: 가채점 MRR {m:.4f}  H@1 {a:.3f}  H@5 {b:.3f}", flush=True)
        if args.write:
            write(HERE / "submission_v23.json", tq, tops)


if __name__ == "__main__":
    main()
