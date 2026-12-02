"""대회 제출 v4 = v3 + 특약 이름 붙이기

v3와 다른 점
- 구간 : 목차(7~9쪽)의 시작 쪽으로 19개 구간(주계약·특약 8개·부표·별첨 등)을 나누고,
         구간마다 따로 청킹 → 한 청크가 두 특약에 걸치지 않음 (정제·500/100 청킹은 v2와 같음)
- 머리말: 청크마다 "[구간 > 제n조 제목]"을 붙여 임베딩·BM25·리랭커 입력에 씀.
         제출 passage는 원문 그대로 (머리말 때문에 500자 예산을 쓰지 않음)
- 특약 지정 질문: 질문에 특약 이름이 있으면 그 구간의 Dense·BM25 상위 후보를 후보 풀에 더하고,
         리랭킹 뒤 그 구간 청크를 앞으로 올림 (채점은 지정된 특약의 조항만 정답으로 인정)

실행: ../venv/bin/python v4.py          → submission_v4.json
      ../venv/bin/python v4.py --eval   → 평가 v2 40문항 대리 채점 + 특약 지정 질문의 구간 일치율
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from baseline import PAGES_JSON, TEMPLATE, validate
from v2 import CHUNK_OVERLAP, CHUNK_SIZE, bigrams, clean_page, norm
from v3 import DEVICE, EMBED_MODEL, EVAL_SET, RERANK_MODEL, RRF_K, TOP_K, tokenize

HERE = Path(__file__).parent
CHUNKS_JSONL = HERE / "chunks_v4.jsonl"
OUT = HERE / "submission_v4.json"
LOG = HERE / "retrieval_log_v4.json"
POOL, RERANK_N, SECTION_POOL = 60, 60, 20

# 목차(7~9쪽) 기준 구간 시작 쪽
SECTIONS = [
    (1, "표지·목차"),
    (11, "약관 가이드북"),
    (15, "약관 요약서"),
    (27, "주요보험용어 해설"),
    (29, "가입부터 지급까지 쉽게 찾기"),
    (32, "주계약 ThePride신한우리아이치아보험PlusⅢ"),
    (78, "주계약 부표"),
    (83, "보철치료보장특약A10"),
    (117, "크라운치료보장특약A10"),
    (149, "특정임플란트치조골이식술치료보장특약A10"),
    (185, "보험금 대리청구 지정서비스특약Ⅱ"),
    (193, "신한단체취급보험료할인특약Ⅱ"),
    (197, "장애인전용보험전환특약"),
    (205, "특정신체부위·질병보장제한부 인수특약"),
    (221, "표준하체인수특약"),
    (231, "별첨1 약관 내용 중 법 관련 인용 조문"),
    (263, "별첨2 재해분류표"),
    (265, "별첨2 장해분류표"),
    (293, "별첨2 치아관련 질병 분류표"),
]
RIDERS = [name for _, name in SECTIONS if "특약" in name]
HEADING = re.compile(r"^(제\d+관\s.*|제\d+조(의\d+)?\s*\S.*|\[?부표\d+\]?\s*｜?.*)$")


def section_of(page):
    return max((s for s in SECTIONS if s[0] <= page), key=lambda s: s[0])[1]


def rider_key(name):
    """질문과 맞춰 보는 키: 공백·문장부호와 A10·Ⅱ 같은 판 표시를 뺀 이름"""
    return re.sub(r"(A10|Ⅱ)$", "", norm(name))


RIDER_KEYS = {rider_key(r): r for r in RIDERS}


def named_rider(question):
    q = norm(question)
    hits = [r for k, r in RIDER_KEYS.items() if k in q]
    return max(hits, key=len) if hits else None


# ---------- 청킹 (구간별) ----------
def chunk(overlap=CHUNK_OVERLAP, path=CHUNKS_JSONL, table_head=False):
    """table_head=True: 표 중간에서 시작하는 청크의 머리말에 그 표의 첫 줄(열 제목)을 붙인다 (v7)"""
    pages = json.loads(PAGES_JSON.read_text(encoding="utf-8"))
    by_sec = {}
    for p in pages:
        t = clean_page(p["text"])
        if t:
            by_sec.setdefault(section_of(p["page"]), []).append((p["page"], t))
    sp = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=overlap,
                                        separators=["\n", " ", ""], add_start_index=True)
    rows = []
    for _, sec in SECTIONS:
        if sec not in by_sec:
            continue
        doc, starts, heads, tables, pos = [], [], [], [], 0
        tstart = None                                   # 진행 중인 표의 (시작 위치, 첫 줄)
        for page, t in by_sec[sec]:
            starts.append((pos, page))
            for line in t.split("\n"):
                if HEADING.match(line) and len(line) <= 60:
                    heads.append((pos, line.strip("[]| ")))
                if line.startswith("|"):
                    if tstart is None:
                        tstart = (pos, line)
                elif tstart is not None:
                    tables.append((tstart[0], pos, tstart[1]))
                    tstart = None
                pos += len(line) + 1
            doc.append(t)
        if tstart is not None:
            tables.append((tstart[0], pos, tstart[1]))
        text = "\n".join(doc)
        for d in sp.create_documents([text]):
            s = d.metadata["start_index"]
            page = max(pg for st, pg in starts if st <= s)
            # 청크 시작 전 마지막 제목, 없으면 청크 안 첫 제목
            head = max((h for h in heads if h[0] <= s), default=None, key=lambda h: h[0])
            if head is None:
                head = next((h for h in heads if h[0] < s + len(d.page_content)), (0, ""))
            prefix = f"[{sec}" + (f" > {head[1]}" if head[1] else "") + "]"
            if table_head:
                th = next((h for a, b, h in tables if a < s < b), None)
                if th:
                    prefix += f"\n{th}"
            rows.append({"chunk_id": f"c{len(rows) + 1:04d}", "page": page, "section": sec,
                         "prefix": prefix, "start": s, "text": d.page_content})
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["text"]) for r in rows]
    print(f"청크 {len(rows)}개 (겹침 {overlap}자, 최대 {max(lens)}자, 150자 미만 {sum(l < 150 for l in lens)}개) → {path.name}")
    return rows


def load_chunks(rebuild=False):
    if rebuild or not CHUNKS_JSONL.exists():
        return chunk()
    return [json.loads(l) for l in CHUNKS_JSONL.open(encoding="utf-8")]


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        full = [f"{c['prefix']}\n{c['text']}" for c in chunks]
        self.full = full
        self.embed = SentenceTransformer(EMBED_MODEL, device=DEVICE)
        self.emb = self.embed.encode([f"passage: {t}" for t in full], normalize_embeddings=True, batch_size=32)
        self.bm25 = BM25Okapi([tokenize(t) for t in full])
        self.reranker = CrossEncoder(RERANK_MODEL, device=DEVICE, max_length=512)
        self.sec = np.array([c["section"] for c in chunks])
        self.grams = [bigrams(norm(c["text"])) for c in chunks]

    def dedup(self, idxs, k=TOP_K):
        picked = []
        for i in idxs:
            g = self.grams[i]
            n = sum(g.values())
            if any(n and sum((g & self.grams[j]).values()) / min(n, sum(self.grams[j].values()) or 1) >= 0.9
                   for j in picked):
                continue
            picked.append(i)
            if len(picked) == k:
                break
        return picked

    def run(self, questions, use_rider=True):
        qe = self.embed.encode([f"query: {q}" for q in questions], normalize_embeddings=True, batch_size=32)
        dense_all = qe @ self.emb.T
        out = []
        for qi, q in enumerate(questions):
            ds = dense_all[qi]
            bs = self.bm25.get_scores(tokenize(q))
            d, b = np.argsort(-ds), np.argsort(-bs)
            rrf = {}
            for lst in (d[:POOL], b[:POOL]):
                for r, i in enumerate(lst):
                    rrf[int(i)] = rrf.get(int(i), 0) + 1 / (RRF_K + r + 1)
            cand = sorted(rrf, key=rrf.get, reverse=True)[:RERANK_N]
            rider = named_rider(q) if use_rider else None
            if rider:
                mask = self.sec == rider
                extra = [int(i) for i in d if mask[i]][:SECTION_POOL] + [int(i) for i in b if mask[i]][:SECTION_POOL]
                cand += [i for i in dict.fromkeys(extra) if i not in cand]
            sc = self.reranker.predict([(q, self.full[i]) for i in cand], batch_size=16)
            ranked = [cand[j] for j in np.argsort(-np.asarray(sc))]
            score = {cand[j]: float(sc[j]) for j in range(len(cand))}
            if rider:
                ranked = [i for i in ranked if self.sec[i] == rider] + [i for i in ranked if self.sec[i] != rider]
            top = self.dedup(ranked)
            out.append({"top": top, "score": score, "rider": rider})
        return out


def proxy_eval(ret):
    E = [e for e in json.loads(EVAL_SET.read_text(encoding="utf-8")) if e.get("in_policy") and e.get("evidence_quote")]

    def hit(i, g):
        G = bigrams(norm(g))
        n = sum(G.values())
        return n > 0 and sum((G & ret.grams[i]).values()) / n >= 0.7

    res = ret.run([e["question"] for e in E])
    mrr = h1 = h5 = 0
    for e, r in zip(E, res):
        p = next((k for k, i in enumerate(r["top"]) if hit(i, e["evidence_quote"])), None)
        if p is not None:
            mrr += 1 / (p + 1); h5 += 1; h1 += p == 0
    n = len(E)
    print(f"대리 평가 {n}문항: MRR@5 {mrr / n:.3f}  Hit@1 {h1 / n:.3f}  Hit@5 {h5 / n:.3f}")

    # 대회 질문 중 특약 이름이 있는 문항: Top-1/Top-5가 그 특약 구간인지 (정답은 모르지만 필요조건)
    qs = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    named = [q for q in qs if named_rider(q["question"])]
    for label, use in (("특약 보정 없음", False), ("특약 보정", True)):
        rr = ret.run([q["question"] for q in named], use_rider=use)
        t1 = sum(ret.sec[r["top"][0]] == named_rider(q["question"]) for q, r in zip(named, rr))
        t5 = sum(sum(ret.sec[i] == named_rider(q["question"]) for i in r["top"]) for q, r in zip(named, rr))
        print(f"  대회 특약 지정 질문 {len(named)}개 [{label}]: Top-1이 그 특약 {t1}/{len(named)}, "
              f"Top-5 중 그 특약 비율 {t5 / (5 * len(named)):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    ret = Retriever(load_chunks(args.rebuild))
    if args.eval:
        proxy_eval(ret)
        return

    qs = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    t0 = time.perf_counter()
    res = ret.run([q["question"] for q in qs])
    print(f"검색 {len(qs)}문항 {time.perf_counter() - t0:.0f}s, 특약 지정 {sum(bool(r['rider']) for r in res)}문항")

    sub = {"results": [{"id": q["id"], "question": q["question"],
                        "contexts": [ret.chunks[i]["text"] for i in r["top"]]} for q, r in zip(qs, res)]}
    OUT.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.write_text(json.dumps([{"id": q["id"], "question": q["question"], "rider": r["rider"],
                                "top5": [{"chunk_id": ret.chunks[i]["chunk_id"], "page": ret.chunks[i]["page"],
                                          "prefix": ret.chunks[i]["prefix"], "score": round(r["score"][i], 4),
                                          "text": ret.chunks[i]["text"]} for i in r["top"]]}
                               for q, r in zip(qs, res)], ensure_ascii=False, indent=1), encoding="utf-8")

    checks, errs, size, _ = validate(OUT)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'NG '} {k}")
    for e in errs[:20]:
        print("   -", e)
    print(f"{OUT.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류 있음'}")


if __name__ == "__main__":
    main()
