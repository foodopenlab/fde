"""v7의 1위 실패 유형 분석 (대리 평가 140문항)

v7 결과(상위 10개)를 v7_proxy_results.json에 저장하고, 1위가 틀린 문항을 다음 유형으로 나눈다.
- 정답 청크 없음   : 어떤 청크도 근거 bigram 70%를 못 채움 (근거가 청크 경계에 걸림)
- 옆 청크          : 1위가 정답 청크의 바로 앞·뒤 청크 (같은 구간)
- 같은 조 다른 청크: 1위가 정답 청크와 같은 조(머리말) 안이지만 이웃은 아님
- 요약서·가이드북  : 1위가 요약서·가이드북·용어해설 청크이고 정답은 본문
- 다른 구간        : 1위가 정답과 다른 구간(다른 특약·주계약 등)
- 같은 구간 다른 조: 나머지
"""
import json
from collections import Counter
from pathlib import Path

import proxy_eval
from rewrite import get_rewrites
from v5 import Retriever5

HERE = Path(__file__).parent
CHUNKS = HERE / "chunks_v7.jsonl"
SAVE = HERE / "v7_proxy_results.json"
SUMMARY_SECS = {"약관 요약서", "약관 가이드북", "주요보험용어 해설", "가입부터 지급까지 쉽게 찾기", "표지·목차"}


def load_results(ret, items):
    if SAVE.exists():
        return json.loads(SAVE.read_text(encoding="utf-8"))
    qs = [it["question"] for it in items]
    res = ret.run5(qs, get_rewrites(qs))
    out = [{"top": r["top"], "top10": r["top10"], "rider": r["rider"]} for r in res]
    SAVE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def main():
    chunks = [json.loads(l) for l in CHUNKS.open(encoding="utf-8")]
    sets = proxy_eval.load_sets()
    items = [it for s in sets.values() for it in s]
    ret = None if SAVE.exists() else Retriever5(chunks)
    res = load_results(ret, items)

    kinds, rank_of_gold, examples = Counter(), Counter(), {}
    for it, r in zip(items, res):
        hits = [i for i, c in enumerate(chunks) if proxy_eval.is_hit(c["text"], c["section"], it)]
        top1 = r["top"][0]
        if top1 in hits:
            continue
        pos = next((k for k, i in enumerate(r["top"]) if i in hits), None)
        rank_of_gold["Top-5 밖" if pos is None else f"{pos + 1}위"] += 1
        t = chunks[top1]
        if not hits:
            kind = "정답 청크 없음(경계에 걸림)"
        elif any(abs(top1 - h) == 1 and chunks[h]["section"] == t["section"] for h in hits):
            kind = "옆 청크"
        elif any(chunks[h]["prefix"].split("\n")[0] == t["prefix"].split("\n")[0] for h in hits):
            kind = "같은 조 다른 청크"
        elif t["section"] in SUMMARY_SECS and all(chunks[h]["section"] not in SUMMARY_SECS for h in hits):
            kind = "요약서·가이드북이 1위"
        elif all(chunks[h]["section"] != t["section"] for h in hits):
            kind = "다른 구간"
        else:
            kind = "같은 구간 다른 조"
        kinds[kind] += 1
        examples.setdefault(kind, []).append((it["question"], it["evidence_quote"][:80], t["prefix"].split("\n")[0][:60]))

    n_miss = sum(kinds.values())
    print(f"1위 실패 {n_miss}/{len(items)}문항")
    print("정답의 실제 순위:", dict(rank_of_gold))
    for k, v in kinds.most_common():
        print(f"  {k}: {v}")
        for q, e, p in examples[k][:2]:
            print(f"     Q {q[:60]}\n       근거 {e}\n       1위 {p}")


if __name__ == "__main__":
    main()
