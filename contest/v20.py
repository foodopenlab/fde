"""대회 제출 v20 = v19 구조 + 인용 단계를 Opus 5.5 헤드리스(`claude -p`, 구독 처리)로

- 인용: headless_quote.ask_headless (claude-opus-5-5, effort medium, 후보 20개, 최선 + 차선 인용) → llm_quote_opus20.json
  문항마다 받는 즉시 저장(중단 후 이어서 실행 가능). 실패한 문항은 v19(Sonnet) 인용으로 대체.
- 1위: Opus 인용 위치 창 / 2위: Opus 차선 인용 창(없거나 겹치면 v19 2위) /
  3위: v19 1위(1위와 다르면, Opus가 틀렸을 때 대비) / 4~5위: 리랭커 순서 청크

출력: submission_v20.json
실행: ../venv/bin/python v20.py
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import quote_check
import v10
import v11
import v13
from baseline import TEMPLATE
from headless_quote import ask_headless
from v15 import RES20, near_dup, write

HERE = Path(__file__).parent
CACHE = HERE / "llm_quote_opus20.json"
SONNET = HERE / "llm_quote_sonnet20.json"
MODEL, WORKERS, DEPTH = "claude-opus-5-5", 6, 20


def main():
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = v13.Locator()
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    res = [{"top": r["top"], "top10": r["top20"], "rider": r["rider"]}
           for r in json.loads(RES20.read_text(encoding="utf-8"))]

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    lock, stat = threading.Lock(), {"ok": 0, "fail": 0, "cost": 0.0}
    todo = [k for k, q in enumerate(qs) if q not in cache]

    def work(k):
        for attempt in range(3):
            try:
                out, raw = ask_headless(qs[k], [full[i] for i in res[k]["top10"][:DEPTH]], model=MODEL)
            except Exception as e:                                # 시간 초과 등
                out, raw = None, {"error": str(e)}
            if out and out.get("quote") is not None:
                with lock:
                    cache[qs[k]] = out
                    stat["ok"] += 1
                    stat["cost"] += raw.get("total_cost_usd") or 0
                    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
                    if stat["ok"] % 25 == 0:
                        print(f"  진행 {stat['ok']}/{len(todo)}", flush=True)
                return
            time.sleep(5 * (attempt + 1))
        with lock:
            stat["fail"] += 1
            print(f"  실패 {tq[k]['id']}: {str(raw)[:200]}", flush=True)

    if todo:
        t0 = time.time()
        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(work, todo))
        print(f"Opus 헤드리스 인용 {stat['ok']}건 성공, {stat['fail']}건 실패, {time.time() - t0:.0f}s, "
              f"정가 환산 ${stat['cost']:.2f} (구독 처리)")

    sonnet = json.loads(SONNET.read_text(encoding="utf-8"))
    v19 = {r["id"]: r["contexts"] for r in json.loads((HERE / "submission_v19.json").read_text(encoding="utf-8"))["results"]}
    v11.DEPTH = DEPTH
    tops, st = [], {"opus": 0, "sonnet_fallback": 0, "alt": 0, "changed": 0, "v19_top1_3rd": 0}
    for t, r, q in zip(tq, res, qs):
        o = cache.get(q)
        if o:
            st["opus"] += 1
        else:
            o = sonnet[q]
            st["sonnet_fallback"] += 1
        prev = v19[t["id"]]
        first = v13.compose(loc, chunks, r, {"passage_id": o["passage_id"], "quote": o["quote"]})[0]
        out = [first]
        alt = None
        if (o.get("alt_quote") or "").strip():
            alt = v13.compose(loc, chunks, r, {"passage_id": o.get("alt_passage_id", 0), "quote": o["alt_quote"]})[0]
            if quote_check.overlap(alt[0], first[0]) >= quote_check.SAME:
                alt = None
        if alt:
            st["alt"] += 1
        else:
            alt = (prev[1], "")
        if not near_dup(alt[0], [x[0] for x in out]):
            out.append(alt)
        if quote_check.overlap(prev[0], first[0]) < quote_check.SAME:
            st["changed"] += 1
            if not near_dup(prev[0], [x[0] for x in out]):
                out.append((prev[0], ""))
                st["v19_top1_3rd"] += 1
        for i in v11.final_top(chunks, r, o, "top1", k=DEPTH):
            if len(out) == v11.TOP_K:
                break
            tx = (chunks[i]["text"], chunks[i]["section"])
            if not near_dup(tx[0], [x[0] for x in out]):
                out.append(tx)
        tops.append(out[:v11.TOP_K])
    write(HERE / "submission_v20.json", tq, tops)
    print(f"Opus 인용 {st['opus']} / Sonnet 대체 {st['sonnet_fallback']}, v19 대비 1위가 크게 바뀐 문항 {st['changed']} "
          f"(v19 1위를 3위에 넣음 {st['v19_top1_3rd']}), 2위 Opus 차선 인용 {st['alt']}")


if __name__ == "__main__":
    main()
