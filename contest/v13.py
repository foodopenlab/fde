"""대회 제출 v13 = v11 + 인용문 위치로 1위 passage 만들기

v11의 남은 실패는 대부분 청크 경계였다: 1위 청크가 정답 조항이 시작되거나 이어지는 지점에서 끝나 정답 문장이 잘림.
Haiku 5.5가 뽑은 근거 문장(llm_quote.json, v11과 같은 캐시)을 구간 원문에서 찾아,
그 문장이 통째로 들어가는 연속된 500자를 잘라 1위 passage로 쓴다. 2~5위는 v11 순서(1위와 거의 같은 청크는 뺌).

인용문 찾기: 정규화(NFKC·공백·문장부호 제거) 텍스트에서 그대로 찾고, 없으면 앞 30자·뒤 30자로 범위를 찾는다.
찾는 구간 순서: 질문이 지정한 특약 → Haiku가 고른 passage의 구간 → v7 상위 청크들의 구간. 같은 구간 안에서는
Haiku가 고른 청크 위치에 가장 가까운 곳. 못 찾으면 v11과 같다.

실행: ../venv/bin/python v13.py          → submission_v13.json (저장된 v7 결과·인용문만 사용, API·리랭킹 없음)
      ../venv/bin/python v13.py --eval   → 180문항 평가 (v11과 비교)
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import proxy_eval
import v10
import v11
from baseline import TEMPLATE, validate
from v2 import CHUNK_SIZE, bigrams, norm

HERE = Path(__file__).parent
OUT = HERE / "submission_v13.json"
LEAD = 0.3            # 남는 자리 중 인용문 앞에 둘 비율


class Locator:
    def __init__(self):
        self.texts = v10.section_texts()
        self.ntext, self.nmap = {}, {}
        for s, t in self.texts.items():
            chars, idx = [], []
            for i, c in enumerate(t):
                for nc in re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", c)):
                    chars.append(nc)
                    idx.append(i)
            self.ntext[s], self.nmap[s] = "".join(chars), idx

    def find(self, sec, quote, near):
        """sec 구간에서 인용문의 원문 (시작, 끝) — near(원문 위치)에 가장 가까운 것"""
        nt, nq = self.ntext[sec], norm(quote)
        if len(nq) < 10:
            return None
        spans = [(m.start(), m.start() + len(nq)) for m in re.finditer(re.escape(nq), nt)]
        if not spans and len(nq) >= 60:
            head, tail = nq[:30], nq[-30:]
            for m in re.finditer(re.escape(head), nt):
                j = nt.find(tail, m.start() + 30, m.start() + int(len(nq) * 1.5))
                if j >= 0:
                    spans.append((m.start(), j + len(tail)))
        if not spans:
            return None
        a, b = min(spans, key=lambda sp: abs(self.nmap[sec][sp[0]] - near))
        return self.nmap[sec][a], self.nmap[sec][b - 1] + 1

    def window(self, sec, a, b):
        t = self.texts[sec]
        if b - a >= CHUNK_SIZE:
            return t[a:a + CHUNK_SIZE]
        start = max(0, a - int((CHUNK_SIZE - (b - a)) * LEAD))
        start = min(start, max(0, len(t) - CHUNK_SIZE))
        return t[start:start + CHUNK_SIZE].strip()


def compose(loc, chunks, r, qt):
    base = [(chunks[i]["text"], chunks[i]["section"]) for i in v11.final_top(chunks, r, qt, "top1", k=v11.DEPTH)]
    quote = qt.get("quote", "").strip()
    if not quote:
        return base[:v11.TOP_K]
    top10 = r["top10"][:v11.DEPTH]
    pid = qt.get("passage_id", 0)
    anchor = chunks[top10[pid - 1]] if 1 <= pid <= len(top10) else chunks[top10[0]]
    secs = ([r["rider"]] if r["rider"] else []) + [anchor["section"]] + [chunks[i]["section"] for i in top10]
    for sec in dict.fromkeys(secs):
        if r["rider"] and sec != r["rider"]:
            continue
        near = anchor["start"] if sec == anchor["section"] else 0
        span = loc.find(sec, quote, near)
        if span:
            w = loc.window(sec, *span)
            gw = bigrams(norm(w))
            rest = [(t, s) for t, s in base
                    if sum((bigrams(norm(t)) & gw).values()) / max(1, sum(bigrams(norm(t)).values())) < 0.9]
            return ([(w, sec)] + rest)[:v11.TOP_K]
    return base[:v11.TOP_K]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    chunks = v10.load_chunks()
    full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
    loc = Locator()

    if args.eval:
        sets = proxy_eval.load_sets()
        proxy_qs = [it["question"] for k, s in sets.items() if k != "real(40)" for it in s]
        res = dict(zip(proxy_qs, json.loads(v11.PROXY_SAVE.read_text(encoding="utf-8"))))
        tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
        res.update(zip([q["question"] for q in tq], json.loads(v11.CONTEST_SAVE.read_text(encoding="utf-8"))))
        qs = list(res)
        quotes = dict(zip(qs, v11.get_quotes(chunks, full, qs, [res[q] for q in qs])))
        found = sum(1 for q in qs if compose(loc, chunks, res[q], quotes[q])[0][0] not in
                    {chunks[i]["text"] for i in res[q]["top10"]})
        print(f"인용문 위치로 1위 passage를 새로 만든 문항 {found}/{len(qs)}")
        proxy_eval.evaluate(lambda b: [[(chunks[i]["text"], chunks[i]["section"])
                                        for i in v11.final_top(chunks, res[q], quotes[q], "top1")] for q in b], "v11")
        proxy_eval.evaluate(lambda b: [compose(loc, chunks, res[q], quotes[q]) for q in b], "v13")
        return

    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    res = json.loads(v11.CONTEST_SAVE.read_text(encoding="utf-8"))
    quotes = v11.get_quotes(chunks, full, qs, res)
    tops = [compose(loc, chunks, r, qt) for r, qt in zip(res, quotes)]
    sub = {"results": [{"id": q["id"], "question": q["question"], "contexts": [t for t, _ in top]}
                       for q, top in zip(tq, tops)]}
    OUT.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    old = {r["id"]: r["contexts"][0] for r in json.loads((HERE / "submission_v11.json").read_text(encoding="utf-8"))["results"]}
    print(f"v11 대비 1위 passage가 바뀐 문항 {sum(old[r['id']] != r['contexts'][0] for r in sub['results'])}/{len(tq)}")
    checks, errs, size, _ = validate(OUT)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'NG '} {k}")
    for e in errs[:20]:
        print("   -", e)
    print(f"{OUT.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류 있음'}")


if __name__ == "__main__":
    main()
