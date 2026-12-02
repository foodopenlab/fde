"""대회 제출 v12 = v7 + 특약 묘사 질문 찾기(Haiku 5.5) + 요약서 감점

실제 대회 질문 40개를 수동 판정한 실패 유형(real_dev.json)에 맞춘 두 가지:
1. 특약 판정: 질문이 이름 대신 묘사로 특약을 가리키는 경우("특별 조건으로 가입한 보험" = 표준하체인수특약)가 있다.
   Haiku 5.5가 질문이 가리키는 특약을 고르고(없으면 "없음"), 이름이 직접 나오지 않아도 v4의 특약 보정을 적용한다.
   결과는 rider_judge.json에 캐시.
2. 요약서 감점: 요약서·가이드북·용어해설·목차 청크가 본문 조항을 이기는 경우가 있어, 리랭커 점수에서 PENALTY를 뺀다.

실행: ../venv/bin/python v12.py          → submission_v12.json
      ../venv/bin/python v12.py --eval   → 180문항(실제 40 포함) 평가로 변형 비교
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import load_dotenv

import proxy_eval
import v4
from baseline import TEMPLATE, validate
from rewrite import get_rewrites
from v5 import Retriever5

load_dotenv(Path(__file__).parent.parent / ".env")

MODEL = "claude-haiku-5-5"
HERE = Path(__file__).parent
CHUNKS_JSONL = HERE / "chunks_v7.jsonl"
CACHE = HERE / "rider_judge.json"
OUT = HERE / "submission_v12.json"
SUMMARY_SECS = {"약관 요약서", "약관 가이드북", "주요보험용어 해설", "가입부터 지급까지 쉽게 찾기", "표지·목차"}
NONE = "없음"

USE_JUDGE, PENALTY = True, 0.0

SYSTEM = f"""치아보험 약관은 주계약과 다음 특약들로 이루어져 있습니다.
- 보철치료보장특약A10: 브릿지·틀니·임플란트 등 보철치료 보장
- 크라운치료보장특약A10: 크라운(씌우기) 치료 보장
- 특정임플란트치조골이식술치료보장특약A10: 임플란트를 위한 뼈이식(치조골이식술) 보장
- 보험금 대리청구 지정서비스특약Ⅱ: 본인이 청구할 수 없을 때 가족 등이 대신 청구하도록 지정
- 신한단체취급보험료할인특약Ⅱ: 단체로 가입할 때 보험료 할인
- 장애인전용보험전환특약: 장애인전용보험으로 전환
- 특정신체부위·질병보장제한부 인수특약: 특정 신체부위·질병을 보장에서 빼고 가입(부담보)
- 표준하체인수특약: 건강상태가 기준에 못 미쳐 보험료 할증·보험금 감액·나이 가산 등 특별 조건으로 가입

가입자의 질문이 이 특약들 중 하나를 분명히 가리키면(이름이 없어도 내용으로 분명하면) 그 특약 이름을, 
주계약이나 약관 전반에 대한 질문이거나 어느 특약인지 분명하지 않으면 "{NONE}"을 고르세요.
치료 종류(크라운·임플란트 등)가 나온다는 것만으로 특약을 고르지 마세요. 주계약도 크라운·발치 등을 보장합니다."""

SCHEMA = {
    "type": "object",
    "properties": {"rider": {"type": "string", "enum": v4.RIDERS + [NONE]}},
    "required": ["rider"],
    "additionalProperties": False,
}
client = anthropic.Anthropic()


def _judge(q):
    for _ in range(3):
        resp = client.messages.create(
            model=MODEL, max_tokens=4000, system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": q}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text:
            try:
                return json.loads(text)["rider"]
            except (json.JSONDecodeError, KeyError):
                pass
    return NONE


def get_judgements(questions):
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    todo = [q for q in dict.fromkeys(questions) if q not in cache]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for q, r in zip(todo, ex.map(_judge, todo)):
                cache[q] = r
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"특약 판정 {len(todo)}개 새로 호출")
    return cache


class Retriever12(Retriever5):
    judge = {}

    def rider_of(self, q):
        named = v4.named_rider(q)
        if named or not USE_JUDGE:
            return named
        r = self.judge.get(q, NONE)
        return None if r == NONE else r

    def rerank_scores(self, q, rw, cand, mode):
        sc = super().rerank_scores(q, rw, cand, mode)
        if PENALTY:
            sc = [s - PENALTY if self.chunks[i]["section"] in SUMMARY_SECS else s for s, i in zip(sc, cand)]
        return sc


def main():
    global USE_JUDGE, PENALTY
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    ret = Retriever12([json.loads(l) for l in CHUNKS_JSONL.open(encoding="utf-8")])

    if args.eval:
        sets = proxy_eval.load_sets()
        qs = [it["question"] for s in sets.values() for it in s]
        rws = get_rewrites(qs)
        Retriever12.judge = get_judgements(qs)
        real = sets["real(40)"]
        changed = [(it["id"], Retriever12.judge[it["question"]]) for it in real
                   if not v4.named_rider(it["question"]) and Retriever12.judge[it["question"]] != NONE]
        print("실제 40문항 중 이름 없이 특약으로 판정된 질문:", changed)
        for uj, pen in ((False, 0.0), (True, 0.0), (False, 0.05), (False, 0.1), (True, 0.05), (True, 0.1)):
            USE_JUDGE, PENALTY = uj, pen
            proxy_eval.evaluate(lambda b: [[(ret.chunks[i]["text"], ret.chunks[i]["section"]) for i in r["top"]]
                                           for r in ret.run5(b, rws)], f"특약판정 {uj} 요약서감점 {pen}")
        return

    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    qs = [q["question"] for q in tq]
    rws = get_rewrites(qs)
    Retriever12.judge = get_judgements(qs)
    t0 = time.perf_counter()
    res = ret.run5(qs, rws)
    print(f"검색 {len(qs)}문항 {time.perf_counter() - t0:.0f}s (특약판정 {USE_JUDGE}, 요약서감점 {PENALTY}), "
          f"이름 없이 특약 판정 {sum(1 for q in qs if not v4.named_rider(q) and Retriever12.judge[q] != NONE)}문항")
    sub = {"results": [{"id": q["id"], "question": q["question"],
                        "contexts": [ret.chunks[i]["text"] for i in r["top"]]} for q, r in zip(tq, res)]}
    OUT.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
    checks, errs, size, _ = validate(OUT)
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'NG '} {k}")
    for e in errs[:20]:
        print("   -", e)
    print(f"{OUT.name} {size / 1024 / 1024:.2f}MB — {'제출 가능' if not errs else '형식 오류 있음'}")


if __name__ == "__main__":
    main()
