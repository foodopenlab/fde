"""검색(R): 대회 파이프라인(contest/ v7 설정)을 질문 하나 단위로 감싼다.

대회와 같은 것
- 청크: 목차 기준 19개 구간별 500자/100자 겹침 + 검색용 머리말 "[구간 > 조 제목]" (+ 표 중간 청크는 표 첫 줄)
- 후보: (원래 질문, 재작성 질문) × (e5-small 벡터, BM25) Top-60 → RRF로 합침
        질문에 특약 이름이 있으면 그 특약 구간 후보를 더하고, 리랭킹 뒤 앞으로 올림
- 리랭크: bge-reranker-v2-m3, 점수 = 0.7·(원래 질문) + 0.3·(재작성 질문), Top-k 중복 제거

대회와 다른 것
- 답변 단계에 넘길 때 청크 앞뒤 원문을 조금 더 붙인다(window). 대회에서 정답 근거가
  인용 문장보다 앞에서 시작하는 경우가 많았고, 청크 경계에서 문장이 잘리는 일을 줄이려는 것.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

CONTEST = Path(__file__).resolve().parent.parent / "contest"
sys.path.insert(0, str(CONTEST))

import v4  # noqa: E402  (contest/v4.py)

CHUNKS_JSONL = CONTEST / "chunks_v7.jsonl"
TOP_K = 5
W_ORIG = 0.7          # 리랭커 점수 = 0.7·원래 질문 + 0.3·재작성 질문 (대회 v7)
WIN_BEFORE, WIN_AFTER = 150, 250   # 답변용 창: 청크 앞 150자, 뒤 250자를 같은 구간 원문에서 더 붙임


def load_chunks():
    import json
    if not CHUNKS_JSONL.exists():
        if not v4.PAGES_JSON.exists():
            import baseline
            baseline.parse()          # contest/policy.pdf → contest/pages.json
        return v4.chunk(path=CHUNKS_JSONL, table_head=True)
    return [json.loads(l) for l in CHUNKS_JSONL.open(encoding="utf-8")]


def section_texts(chunks):
    """청크의 start 위치로 구간 원문을 다시 이어 붙인다 (겹침은 같은 글자라 덮어써도 됨)"""
    out = {}
    for c in chunks:
        buf = out.setdefault(c["section"], [])
        need = c["start"] + len(c["text"]) - len(buf)
        if need > 0:
            buf.extend([""] * need)
        for k, ch in enumerate(c["text"]):
            buf[c["start"] + k] = ch
    return {s: "".join(ch or " " for ch in buf) for s, buf in out.items()}


class Retriever(v4.Retriever):
    def __init__(self):
        super().__init__(load_chunks())
        self.sections = section_texts(self.chunks)

    def _lists(self, query):
        qe = self.embed.encode([f"query: {query}"], normalize_embeddings=True)[0]
        d = np.argsort(-(self.emb @ qe))
        b = np.argsort(-self.bm25.get_scores(v4.tokenize(query)))
        return d, b

    def search(self, question, rewrite=None, k=TOP_K):
        """반환: [{chunk_id, section, prefix, page, text, window, score}] (리랭커 점수 높은 순)"""
        queries = [question] + ([rewrite] if rewrite and rewrite.strip() and rewrite != question else [])
        lists = [self._lists(q) for q in queries]
        rrf = {}
        for d, b in lists:
            for lst in (d[:v4.POOL], b[:v4.POOL]):
                for r, i in enumerate(lst):
                    rrf[int(i)] = rrf.get(int(i), 0) + 1 / (v4.RRF_K + r + 1)
        cand = sorted(rrf, key=rrf.get, reverse=True)[:v4.RERANK_N]

        rider = v4.named_rider(question) or (v4.named_rider(rewrite) if rewrite else None)
        if rider:
            mask = self.sec == rider
            d, b = lists[0]
            extra = [int(i) for i in d if mask[i]][:v4.SECTION_POOL] + [int(i) for i in b if mask[i]][:v4.SECTION_POOL]
            cand += [i for i in dict.fromkeys(extra) if i not in cand]

        sc = np.asarray(self.reranker.predict([(question, self.full[i]) for i in cand], batch_size=16), dtype=float)
        if len(queries) > 1:
            sr = np.asarray(self.reranker.predict([(queries[1], self.full[i]) for i in cand], batch_size=16), dtype=float)
            sc = W_ORIG * sc + (1 - W_ORIG) * sr
        ranked = [cand[j] for j in np.argsort(-sc)]
        if rider:
            ranked = [i for i in ranked if self.sec[i] == rider] + [i for i in ranked if self.sec[i] != rider]
        score = {cand[j]: float(sc[j]) for j in range(len(cand))}
        return [self._hit(i, score[i]) for i in self.dedup(ranked, k)], rider

    def _hit(self, i, score):
        c = self.chunks[i]
        full = self.sections[c["section"]]
        a = max(0, c["start"] - WIN_BEFORE)
        b = min(len(full), c["start"] + len(c["text"]) + WIN_AFTER)
        # 창 양 끝은 줄 경계에 맞춘다 (문장이 중간에서 시작·끝나지 않게)
        if a > 0:
            nl = full.find("\n", a, c["start"])
            a = nl + 1 if nl != -1 else a
        nl = full.rfind("\n", c["start"] + len(c["text"]), b)
        b = nl if nl != -1 else b
        return {"chunk_id": c["chunk_id"], "section": c["section"], "prefix": c["prefix"].split("\n")[0],
                "page": c["page"], "text": c["text"], "window": full[a:b].strip(), "score": round(score, 4)}


@lru_cache(maxsize=1)
def get_retriever():
    return Retriever()


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "크라운치료는 어떤 치료를 말하나요?"
    hits, rider = get_retriever().search(q)
    print(f"특약: {rider}")
    for h in hits:
        print(f"{h['score']:.3f} p.{h['page']} {h['prefix']}\n   {h['text'][:120]!r}")
