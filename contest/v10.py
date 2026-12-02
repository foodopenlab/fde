"""대회 제출 v10 = v7 + 문장 중심 passage

v7은 정답 근처(옆 청크·같은 조)까지 찾고도 1위 청크에 정답 문장이 없어서 놓치는 경우가 많다.
passage는 원문의 연속된 500자면 되므로, 미리 자른 청크 대신 정답 문장을 가운데 두고 잘라 제출한다.

1. v7로 상위 청크를 고른다 (v7과 같은 검색·리랭크·특약 보정).
2. 상위 N_CHUNKS개 청크와 앞뒤 CONTEXT자 범위의 구간 원문을 문장(줄·"다." 경계) 단위로 나눈다.
3. 문장마다 리랭커 점수(0.7·원래 질문 + 0.3·재작성 질문, 입력은 "[구간 > 조]" + 문장)를 매기고,
   부모 청크의 v7 점수를 GAMMA만큼 섞는다.
4. 점수 순으로 문장을 고르고, 그 문장 앞 LEAD자 안의 문장 경계에서 시작하는 500자를 passage로 만든다.
   이미 고른 passage 안에 들어 있는 문장은 건너뛴다.

MODE: "windows" = 5개 모두 문장 중심 passage, "mixed" = 1위만 문장 중심 passage + 2~5위는 v7 청크

실행: ../venv/bin/python v10.py          → submission_v10.json
      ../venv/bin/python v10.py --eval   → 140문항 대리 평가 (v7 0.933과 비교)
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import proxy_eval
import v4
from baseline import TEMPLATE, validate
from rewrite import get_rewrites
from v2 import CHUNK_SIZE, bigrams, norm
from v5 import Retriever5

HERE = Path(__file__).parent
CHUNKS_JSONL = HERE / "chunks_v7.jsonl"
PROXY_SAVE = HERE / "v7_proxy_results.json"      # analyze_misses.py가 저장한 v7 결과 (140문항)
CONTEST_SAVE = HERE / "v7_contest_results.json"
OUT = HERE / "submission_v10.json"

N_CHUNKS, CONTEXT, LEAD, TOP_K = 5, 200, 120, 5
GAMMA, MODE = 0.5, "mixed"
BOUNDARY = re.compile(r"\n|(?<=다\.)\s+")


def load_chunks():
    rows = [json.loads(l) for l in CHUNKS_JSONL.open(encoding="utf-8")] if CHUNKS_JSONL.exists() else []
    if not rows or "start" not in rows[0]:
        rows = v4.chunk(path=CHUNKS_JSONL, table_head=True)
    return rows


def section_texts():
    pages = json.loads(v4.PAGES_JSON.read_text(encoding="utf-8"))
    by_sec = {}
    for p in pages:
        t = v4.clean_page(p["text"])
        if t:
            by_sec.setdefault(v4.section_of(p["page"]), []).append(t)
    return {k: "\n".join(v) for k, v in by_sec.items()}


def split_units(text):
    """문장 단위 (시작, 끝) 목록"""
    units, pos = [], 0
    for m in BOUNDARY.finditer(text):
        if m.start() > pos:
            units.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        units.append((pos, len(text)))
    return [(a, b) for a, b in units if text[a:b].strip()]


class Builder:
    def __init__(self, ret):
        self.ret = ret
        self.chunks = ret.chunks
        self.texts = section_texts()
        self.units = {s: split_units(t) for s, t in self.texts.items()}
        for c in self.chunks[:50]:                    # 청크 위치가 구간 원문과 맞는지 확인
            assert self.texts[c["section"]][c["start"]:c["start"] + len(c["text"])] == c["text"], c["chunk_id"]

    def head_of(self, sec, pos):
        """pos 위치를 포함하는 청크의 머리말(첫 줄)"""
        best = None
        for c in self.chunks:
            if c["section"] == sec and c["start"] <= pos:
                best = c
        return best["prefix"].split("\n")[0] if best else f"[{sec}]"

    def window(self, sec, ustart):
        text, units = self.texts[sec], self.units[sec]
        start = next((a for a, _ in units if a >= ustart - LEAD), ustart)
        return start, min(len(text), start + CHUNK_SIZE)

    def build(self, q, rw, r):
        ret, cand_chunks = self.ret, r["top10"][:N_CHUNKS]
        rider = r["rider"]
        chunk_sc = dict(zip(cand_chunks, ret.rerank_scores(q, rw, cand_chunks, "avgrw:0.7")))
        cand, parent = [], {}
        for ci in cand_chunks:
            c = self.chunks[ci]
            sec = c["section"]
            if rider and sec != rider:
                continue
            lo, hi = c["start"] - CONTEXT, c["start"] + len(c["text"]) + CONTEXT
            for a, b in self.units[sec]:
                if b > lo and a < hi and (sec, a) not in parent:
                    parent[(sec, a)] = ci
                    cand.append((sec, a, b))
        if not cand:
            return None
        inputs = [f"{self.head_of(s, a)}\n{self.texts[s][a:b]}" for s, a, b in cand]
        ret.full_backup = ret.full
        # rerank_scores는 ret.full[i]를 쓰므로 임시 인덱스 공간을 만들어 재사용
        base = len(ret.full)
        ret.full = ret.full + inputs
        try:
            us = ret.rerank_scores(q, rw, list(range(base, base + len(inputs))), "avgrw:0.7")
        finally:
            ret.full = ret.full_backup
            for k in range(base, base + len(inputs)):         # 임시 인덱스 캐시 제거 (다음 질문과 충돌 방지)
                for qq in (q, rw["rewrite"]):
                    ret._cache.pop((qq, k), None)
        us = np.asarray(us)
        cs = np.asarray([chunk_sc[parent[(s, a)]] for s, a, _ in cand])
        z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
        final = z(us) + GAMMA * z(cs)
        order = np.argsort(-final)
        windows = []
        for j in order:
            s, a, b = cand[j]
            if any(s == ws and a >= w0 and b <= w1 for ws, w0, w1 in windows):
                continue
            w0, w1 = self.window(s, a)
            windows.append((s, w0, w1))
            if len(windows) == TOP_K:
                break
        return [self.texts[s][w0:w1].strip() for s, w0, w1 in windows], [s for s, _, _ in windows]


def compose(builder, q, rw, r, mode):
    ret = builder.ret
    chunk_texts = [(ret.chunks[i]["text"], ret.chunks[i]["section"]) for i in r["top"]]
    got = builder.build(q, rw, r)
    if not got:
        return chunk_texts
    wins = list(zip(*got))
    if mode == "windows":
        out = wins
    else:                                                       # mixed: 1위만 문장 중심
        first = wins[0]
        g0 = bigrams(norm(first[0]))
        rest = [(t, s) for t, s in chunk_texts
                if sum((bigrams(norm(t)) & g0).values()) / max(1, sum(bigrams(norm(t)).values())) < 0.9]
        out = [first] + rest
    seen, uniq = set(), []
    for t, s in out + chunk_texts:                              # 5개가 안 되면 v7 청크로 채움
        if t not in seen:
            seen.add(t); uniq.append((t, s))
    return uniq[:TOP_K]


def v7_results(ret, qs, save):
    if save.exists():
        res = json.loads(save.read_text(encoding="utf-8"))
        if len(res) == len(qs):
            return res
    res = ret.run5(qs, get_rewrites(qs))
    res = [{"top": r["top"], "top10": r["top10"], "rider": r["rider"]} for r in res]
    save.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def main():
    global GAMMA
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    ret = Retriever5(load_chunks())
    builder = Builder(ret)

    if args.eval:
        sets = proxy_eval.load_sets()
        qs = [it["question"] for s in sets.values() for it in s]
        rws = get_rewrites(qs)
        res = dict(zip(qs, v7_results(ret, qs, PROXY_SAVE)))
        proxy_eval.evaluate(lambda b: [[(ret.chunks[i]["text"], ret.chunks[i]["section"]) for i in res[q]["top"]]
                                       for q in b], "v7")
        for g in (0.0, 0.5, 1.0):
            GAMMA = g
            for mode in ("mixed", "windows"):
                proxy_eval.evaluate(lambda b, m=mode: [compose(builder, q, rws[q], res[q], m) for q in b],
                                    f"{mode} GAMMA {g}")
        return

    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    rws = get_rewrites(qs)
    t0 = time.perf_counter()
    res = v7_results(ret, qs, CONTEST_SAVE)
    tops = [compose(builder, q, rws[q], r, MODE) for q, r in zip(qs, res)]
    print(f"검색+문장 passage {len(qs)}문항 {time.perf_counter() - t0:.0f}s (MODE {MODE}, GAMMA {GAMMA})")
    sub = {"results": [{"id": q["id"], "question": q["question"], "contexts": [t for t, _ in top]}
                       for q, top in zip(tq, tops)]}
    OUT.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    checks, errs, size, _ = validate(OUT)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'NG '} {k}")
    for e in errs[:20]:
        print("   -", e)
    print(f"{OUT.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류 있음'}")


if __name__ == "__main__":
    main()
