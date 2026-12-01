"""IT 문의 채점(scoring) 태스크 평가 러너.

사용 예:
    ./venv/bin/python eval_scoring_runner.py --dry-run --prompt v2
    ./venv/bin/python eval_scoring_runner.py --prompt v1 --sample 10 --note "스모크"
    ./venv/bin/python eval_scoring_runner.py --prompt v2 --note "v2 전체"

설계 메모
---------
1) 정답: eval_scoring.jsonl 의 scores(M1~M5)는 build_eval_scoring.py 가 구성요소에서
   루브릭으로 기계적으로 유도한 값이다(손으로 매기지 않음).

2) 공통 축은 M1 뿐: v1(llm_scoring.py)은 "정보 완성도 0~2" 점수 1개, v2 는 M1~M5 5개다.
   v1 점수는 M1(정보 충분성)과 비교한다. v1 은 루브릭이 없으므로 M1 정의와
   해석이 어긋날 수 있다는 점 자체가 측정 대상이다.

3) v2 의 앞 단계 입력(<분류>, <추출>)은 **고정 캐시**를 쓴다.
   문항마다 분류 v2 → 추출 v2 를 한 번만 돌려 eval_results/scoring_upstream_cache.jsonl 에
   저장하고, 모든 반복·실행이 같은 입력을 쓴다. 매번 새로 돌리면 앞 단계의 실행 변동이
   채점 점수에 섞여 채점 프롬프트만의 변동을 볼 수 없기 때문이다.
   캐시는 분류/추출 프롬프트 sha 가 바뀌면 자동으로 다시 만든다. 캐시 생성 비용은
   cost.csv 에 task=scoring_upstream 으로 따로 남긴다.

4) 프롬프트는 ast 로 상수만 읽는다(llm_scoring.py 는 모듈 레벨에서 API 를 호출하므로
   import 금지). 분류/추출 프롬프트는 각 러너의 load_prompt 를 재사용한다.

5) M1 지표: accuracy, MAE, QWK(quadratic weighted kappa — 0↔2 처럼 크게 틀릴수록 벌점이 큼),
   within1(±1 이내 비율). 실행마다 M1 혼동행렬 CSV 를 남긴다.
"""

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2048

import eval_runner  # noqa: E402  (분류 프롬프트 로더·비용 단가 재사용)
import eval_extract_runner  # noqa: E402  (추출 프롬프트 로더 재사용)
from eval_runner import COST_CSV, COST_HEADER, cost_of  # noqa: E402

PROMPT_SOURCES = {
    "v1": ("llm_scoring.py", "SYSTEM_PROMPT"),
    "v2": ("llm_scoring_v2.py", "SCORING_SYSTEM_PROMPT"),
    "v3": ("llm_scoring_v3.py", "SCORING_SYSTEM_PROMPT"),  # v2 + M2/M3/M4 루브릭 명확화
    "v4": ("llm_scoring_v4.py", "SCORING_SYSTEM_PROMPT"),  # v3 + M1 규칙 명시·M1 마지막 채점
    "v5": ("llm_scoring_v5.py", "SCORING_SYSTEM_PROMPT"),  # v3 기반, 모델은 S 만 판단·M1 은 코드 계산
}
METRICS = ["M1", "M2", "M3", "M4", "M5"]
PARSE_FAIL = -1

RESULT_DIR = "eval_results"
RUNS_CSV = os.path.join(RESULT_DIR, "scoring_runs.csv")
UPSTREAM_CACHE = os.path.join(RESULT_DIR, "scoring_upstream_cache.jsonl")

RUNS_HEADER = [
    "run_id", "datetime", "dataset", "n", "model", "prompt_ver", "prompt_sha256", "upstream_sha",
    "m1_acc", "m1_mae", "m1_qwk", "m1_within1",
    "m2_acc", "m3_acc", "m4_acc", "m5_acc", "metric_mean_acc", "total_mae", "exact_all5",
    "elapsed_sec", "parse_fail", "note",
]


def load_prompt(version):
    path, name = PROMPT_SOURCES[version]
    with open(path, encoding="utf-8") as fp:
        tree = ast.parse(fp.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise SystemExit("{} 에서 {} 를 찾을 수 없습니다".format(path, name))


def sha12(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_dataset(path, sample=None, seed=0, limit=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for r in rows:
        for k in ("id", "inquiry", "scores"):
            if k not in r:
                raise SystemExit("{} 에 {} 필드가 없습니다".format(r.get("id"), k))
    if sample:
        rows = random.Random(seed).sample(rows, min(sample, len(rows)))
        rows.sort(key=lambda r: r["id"])
    elif limit:
        rows = rows[:limit]
    return rows


# ------------------------------------------------------------------ API 호출


def call(client, system, user):
    """1회 호출 + 1회 재시도. 인증 오류는 즉시 전체 중단(0점 기록이 쌓이는 것 방지)."""
    last = None
    for attempt in range(2):
        started = time.time()
        try:
            resp = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=system,
                                          messages=[{"role": "user", "content": user}])
            u = resp.usage
            usage = {"input": u.input_tokens, "output": u.output_tokens,
                     "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                     "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            return text, usage, int((time.time() - started) * 1000)
        except anthropic.AuthenticationError as exc:
            sys.stderr.write("\n[중단] API 인증 실패 — .env 의 ANTHROPIC_API_KEY 를 확인하세요: {}\n".format(exc))
            os._exit(2)
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt == 0:
                time.sleep(2.0)
    return "API_ERROR: {}".format(last), {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}, 0


# ------------------------------------------------------------- 앞 단계 캐시


def upstream_prompts():
    cls = eval_runner.load_prompt("v2")
    ext = eval_extract_runner.load_prompt("v2")
    return cls, ext, sha12(cls + "\x00" + ext)


def _section_after(text, marker):
    return text.rsplit(marker, 1)[1].strip() if marker in text else ""


def build_upstream(rows, concurrency):
    """분류 v2 → 추출 v2 결과를 문항별로 캐시. llm_scoring_v2.py 의 체인과 같은 파싱을 쓴다."""
    cls_prompt, ext_prompt, up_sha = upstream_prompts()
    cache = {}
    if os.path.exists(UPSTREAM_CACHE):
        for line in open(UPSTREAM_CACHE, encoding="utf-8"):
            d = json.loads(line)
            if d["upstream_sha"] == up_sha:
                cache[d["inquiry"]] = d
    todo = [r for r in rows if r["inquiry"] not in cache]
    if not todo:
        return cache, up_sha

    print("앞 단계 캐시 생성: {}건 (분류 v2 → 추출 v2)".format(len(todo)))
    client = anthropic.Anthropic()
    tot = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    cost = 0.0

    def one(row):
        q = row["inquiry"]
        cls_text, u1, _ = call(client, cls_prompt, "<문의>\n{}\n</문의>".format(q))
        category = _section_after(cls_text, "### 5. 분류")
        ext_text, u2, _ = call(client, ext_prompt,
                               "<분류>{}</분류>\n<문의>\n{}\n</문의>".format(category or "빈값", q))
        extracted = _section_after(ext_text, "### 5. 추출 결과")
        return {"inquiry": q, "upstream_sha": up_sha, "category": category,
                "extracted": extracted}, (u1, u2)

    started = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for rec, usages in pool.map(one, todo):
            cache[rec["inquiry"]] = rec
            with open(UPSTREAM_CACHE, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            for u in usages:
                for k in tot:
                    tot[k] += u[k]
                cost += cost_of(u)
    elapsed = time.time() - started
    now = datetime.now()
    _append_cost(now.strftime("%Y%m%d-%H%M%S") + "u", now, "scoring_upstream", "cls_v2+ext_v2",
                 len(todo) * 2, tot, [], elapsed, cost, "앞 단계 캐시 생성 upstream_sha={}".format(up_sha))
    print("  완료 {:.1f}s · ${:.5f}".format(elapsed, cost))
    return cache, up_sha


# -------------------------------------------------------------------- 파싱


def parse_v1(text):
    """v1 은 '점수 숫자만' 출력하도록 지시됨. 첫 번째 0~2 단독 숫자를 쓴다."""
    m = re.search(r"(?<![\d.])([0-2])(?![\d.])", text)
    return {"M1": int(m.group(1)) if m else PARSE_FAIL}


V2_ROW = {m: re.compile(r"^\|\s*\**\s*" + m + r"[^|]*\|\s*\**\s*([0-2])\s*\**\s*\|", re.MULTILINE)
          for m in METRICS}
V2_BULLET = {m: re.compile(r"\*\*\s*" + m + r"[^*]*\*\*\s*[:：]\s*([0-2])\s*점") for m in METRICS}


def parse_v2(text):
    """### 5. 점수표 의 표 행을 우선, 없으면 ### 2 의 '- **M1 ...**: n점' 줄을 쓴다."""
    table = _section_after(text, "### 5. 점수표") or text
    out = {}
    for m in METRICS:
        hit = V2_ROW[m].search(table) or V2_BULLET[m].search(text)
        out[m] = int(hit.group(1)) if hit else PARSE_FAIL
    return out


S_ROW = re.compile(r"^\|\s*\**\s*S\b[^|]*\|\s*\**\s*([0-2])\s*\**\s*\|", re.MULTILINE)


def parse_v5(text):
    """M2~M5 는 v2 파서, S 는 표에서 읽고 M1 은 llm_scoring_v5.compute_m1 과 같은 공식으로 계산."""
    out = parse_v2(text)
    hit = S_ROW.search(_section_after(text, "### 5. 점수표") or text)
    s = int(hit.group(1)) if hit else PARSE_FAIL
    if PARSE_FAIL in (s, out["M2"], out["M4"]):
        out["M1"] = PARSE_FAIL
    else:
        out["M1"] = 0 if s == 0 else (2 if s == 2 and out["M2"] >= 1 and out["M4"] >= 1 else 1)
    return out


PARSERS = {"v1": parse_v1, "v2": parse_v2, "v3": parse_v2, "v4": parse_v2, "v5": parse_v5}


# -------------------------------------------------------------------- 메트릭


def qwk(gold, pred, k=3):
    """Quadratic weighted kappa (0~2 순서형). 예측이 한 값으로만 몰리면 0 에 가깝다."""
    n = len(gold)
    if n == 0:
        return 0.0
    obs = [[0] * k for _ in range(k)]
    for g, p in zip(gold, pred):
        obs[g][p] += 1
    hg = [sum(obs[i]) for i in range(k)]
    hp = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * hg[i] * hp[j] / n
    return 1 - num / den if den else 0.0


def compute_metrics(results, version):
    used = ["M1"] if version == "v1" else METRICS
    out = {"n": len(results), "parse_fail": 0}
    for r in results:
        r["ok"] = {m: r["pred"][m] == r["row"]["scores"][m] for m in used}
        out["parse_fail"] += sum(1 for m in used if r["pred"][m] == PARSE_FAIL)
    n = len(results) or 1
    for m in used:
        out[m + "_acc"] = sum(r["ok"][m] for r in results) / n
    # M1: 파싱 실패는 정확도에서는 오답, MAE/QWK 에서는 최대 오차(2)로 본다.
    g1 = [r["row"]["scores"]["M1"] for r in results]
    p1 = [r["pred"]["M1"] for r in results]
    p1_safe = [p if p != PARSE_FAIL else (0 if g == 2 else 2) for g, p in zip(g1, p1)]
    out["M1_mae"] = sum(abs(g - p) for g, p in zip(g1, p1_safe)) / n
    out["M1_qwk"] = qwk(g1, p1_safe)
    out["M1_within1"] = sum(abs(g - p) <= 1 for g, p in zip(g1, p1_safe)) / n
    out["M1_confusion"] = [[sum(1 for g, p in zip(g1, p1_safe) if g == i and p == j) for j in range(3)]
                           for i in range(3)]
    if version != "v1":
        out["metric_mean_acc"] = sum(out[m + "_acc"] for m in METRICS) / len(METRICS)
        tm = []
        for r in results:
            preds = [r["pred"][m] for m in METRICS]
            if PARSE_FAIL in preds:
                tm.append(10)
            else:
                tm.append(abs(sum(preds) - r["row"]["total"]))
        out["total_mae"] = sum(tm) / n
        out["exact_all5"] = sum(all(r["ok"].values()) for r in results) / n
    return out


# ------------------------------------------------------------------ 저장/출력


def _append_cost(run_id, now, task, ver, n, tot, lat, elapsed, cost, note):
    exists = os.path.exists(COST_CSV)
    lat = sorted(lat)
    pick = lambda q: lat[min(int(len(lat) * q), len(lat) - 1)] if lat else 0  # noqa: E731
    nn = n or 1
    with open(COST_CSV, "a", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        if not exists:
            w.writerow(COST_HEADER)
        w.writerow([
            run_id, now.replace(microsecond=0).isoformat(), task, ver, MODEL, n,
            tot["input"], tot["output"], tot["cache_read"], tot["cache_write"],
            "{:.1f}".format(tot["input"] / nn), "{:.1f}".format(tot["output"] / nn),
            pick(0.50), pick(0.95), int(sum(lat) / len(lat)) if lat else 0,
            "{:.1f}".format(elapsed), "{:.2f}".format(nn / elapsed if elapsed else 0),
            "{:.6f}".format(cost), "{:.6f}".format(cost / nn), "{:.4f}".format(cost / nn * 1000),
            note,
        ])


def _f(x):
    return "" if x is None else "{:.4f}".format(x)


def save(run_id, now, args, prompt_sha, up_sha, results, met, elapsed):
    os.makedirs(RESULT_DIR, exist_ok=True)
    exists = os.path.exists(RUNS_CSV)
    with open(RUNS_CSV, "a", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        if not exists:
            w.writerow(RUNS_HEADER)
        w.writerow([
            run_id, now.replace(microsecond=0).isoformat(), args.dataset, met["n"], MODEL,
            args.prompt, prompt_sha, up_sha or "",
            _f(met["M1_acc"]), _f(met["M1_mae"]), _f(met["M1_qwk"]), _f(met["M1_within1"]),
        ] + [_f(met.get(m + "_acc")) for m in METRICS[1:]] + [
            _f(met.get("metric_mean_acc")), _f(met.get("total_mae")), _f(met.get("exact_all5")),
            "{:.1f}".format(elapsed), met["parse_fail"], args.note,
        ])
    with open(os.path.join(RESULT_DIR, "{}_scoring_predictions.csv".format(run_id)), "w",
              encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["id", "inquiry"] + ["gold_" + m for m in METRICS] + ["pred_" + m for m in METRICS]
                   + ["n_wrong", "category", "extracted", "latency_ms", "raw_output"])
        for r in results:
            row = r["row"]
            preds = [r["pred"].get(m, "") for m in METRICS]
            w.writerow([row["id"], row["inquiry"]] + [row["scores"][m] for m in METRICS] + preds
                       + [sum(not v for v in r["ok"].values()), r.get("category", ""),
                          (r.get("extracted") or "").replace("\n", " / "), r["latency_ms"],
                          r["raw"].replace("\r\n", "\n").replace("\n", " / ")])
    with open(os.path.join(RESULT_DIR, "{}_scoring_m1_confusion.csv".format(run_id)), "w",
              encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["gold\\pred", "0", "1", "2"])
        for i in range(3):
            w.writerow([i] + met["M1_confusion"][i])


def print_summary(met, version, run_id, cost_line):
    print("\n" + "=" * 64)
    print("run {} · prompt {} · n={}".format(run_id, version, met["n"]))
    print("M1  acc {:.3f} · MAE {:.3f} · QWK {:.3f} · ±1 이내 {:.3f}".format(
        met["M1_acc"], met["M1_mae"], met["M1_qwk"], met["M1_within1"]))
    if version != "v1":
        print("    " + " · ".join("{} {:.3f}".format(m, met[m + "_acc"]) for m in METRICS))
        print("    지표 평균 {:.3f} · 합계 MAE {:.3f} · 5개 모두 정답 {:.3f}".format(
            met["metric_mean_acc"], met["total_mae"], met["exact_all5"]))
    print("M1 혼동행렬 (행=정답, 열=예측)")
    for i in range(3):
        print("   {} | {}".format(i, "  ".join("{:3d}".format(x) for x in met["M1_confusion"][i])))
    print("파싱 실패 {}".format(met["parse_fail"]))
    print(cost_line)


def rescore(run_ids, dataset):
    """저장된 *_scoring_predictions.csv 를 현재 데이터셋 정답으로 다시 채점한다(API 호출 없음).

    정답 라벨이 바뀌었을 때 기존 실행을 같은 기준으로 맞추기 위한 기능이다.
    새 run_id(끝에 r)로 scoring_runs.csv 에 추가하고 note 에 데이터셋 해시와 원본 run_id 를 남긴다.
    """
    rows_by_id = {r["id"]: r for r in load_dataset(dataset)}
    ds_sha = hashlib.sha256(open(dataset, "rb").read()).hexdigest()[:8]
    src_runs = {r["run_id"]: r for r in csv.DictReader(open(RUNS_CSV, encoding="utf-8"))}
    for src in run_ids:
        meta = src_runs[src]
        version = meta["prompt_ver"]
        results = []
        for p in csv.DictReader(open(os.path.join(RESULT_DIR, "{}_scoring_predictions.csv".format(src)),
                                     encoding="utf-8")):
            pred = {m: int(p["pred_" + m]) for m in METRICS if p["pred_" + m] != ""}
            results.append({"row": rows_by_id[p["id"]], "pred": pred, "raw": p["raw_output"],
                            "latency_ms": int(p["latency_ms"] or 0), "category": p["category"],
                            "extracted": p["extracted"]})
        met = compute_metrics(results, version)
        time.sleep(1)  # run_id 충돌 방지
        now = datetime.now()
        run_id = now.strftime("%Y%m%d-%H%M%S") + "r"

        class A:  # save() 가 기대하는 args 모양
            pass
        a = A()
        a.dataset, a.prompt = meta["dataset"], version
        a.note = "[rescore ds:{} of {}] {}".format(ds_sha, src, meta["note"])
        save(run_id, now, a, meta["prompt_sha256"], meta["upstream_sha"], results, met,
             float(meta["elapsed_sec"]))
        print("{} → {}  {}  M1 {} → {:.4f}".format(src, run_id, version, meta["m1_acc"], met["M1_acc"]))
    return 0


# ------------------------------------------------------------------------ CLI


def main(argv=None):
    p = argparse.ArgumentParser(description="IT 문의 채점 태스크 평가 러너")
    p.add_argument("--prompt", choices=["v1", "v2", "v3", "v4", "v5"])
    p.add_argument("--rescore", nargs="+", metavar="RUN_ID",
                   help="저장된 예측을 API 재호출 없이 현재 정답(데이터셋)으로 다시 채점")
    p.add_argument("--note", help="변경사항 메모 (CSV 저장). --dry-run 제외 필수")
    p.add_argument("--dataset", default="eval_scoring.jsonl")
    p.add_argument("--sample", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.rescore:
        return rescore(args.rescore, args.dataset)
    if not args.prompt:
        p.error("--prompt 는 필수입니다 (--rescore 제외)")
    if not args.dry_run and not args.note:
        p.error("--note 는 필수입니다 (--dry-run 제외)")

    prompt = load_prompt(args.prompt)
    prompt_sha = sha12(prompt)
    parser = PARSERS[args.prompt]
    rows = load_dataset(args.dataset, args.sample, args.seed, args.limit)

    if args.dry_run:
        print("[dry-run] {}문항 · prompt {} ({}자, sha {})".format(len(rows), args.prompt, len(prompt), prompt_sha))
        for m in METRICS:
            d = [sum(1 for r in rows if r["scores"][m] == v) for v in range(3)]
            print("  {} 정답 분포 0/1/2 = {}".format(m, d))
        if args.prompt != "v1":
            print("  앞 단계 sha {}".format(upstream_prompts()[2]))
        print("  파서 점검 v1('2') → {} · v2(표) → {}".format(
            parse_v1("2"), parse_v2("### 5. 점수표\n| M1 정보 충분성 | 1 |\n| M2 재현 가능성 | 0 |\n"
                                     "| M3 영향 범위 명확성 | 2 |\n| M4 대상 식별 가능성 | 1 |\n| M5 조치 이력 | 0 |")))
        return 0

    up_cache, up_sha = (build_upstream(rows, args.concurrency) if args.prompt != "v1" else ({}, None))

    def user_msg(row):
        q = row["inquiry"]
        if args.prompt == "v1":
            return "<문의>\n{}\n</문의>".format(q)
        up = up_cache[q]
        return "<분류>{}</분류>\n<추출>\n{}\n</추출>\n<문의>\n{}\n</문의>".format(
            up["category"] or "빈값", up["extracted"], q)

    client = anthropic.Anthropic()

    def one(row):
        text, usage, lat = call(client, prompt, user_msg(row))
        up = up_cache.get(row["inquiry"], {})
        return {"row": row, "pred": parser(text), "raw": text, "usage": usage, "latency_ms": lat,
                "category": up.get("category"), "extracted": up.get("extracted")}

    now = datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S")
    print("평가 시작: n={} prompt={} sha={}".format(len(rows), args.prompt, prompt_sha))
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(one, rows))
    elapsed = time.time() - started

    met = compute_metrics(results, args.prompt)
    save(run_id, now, args, prompt_sha, up_sha, results, met, elapsed)

    tot = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    cost = 0.0
    for r in results:
        for k in tot:
            tot[k] += r["usage"][k]
        cost += cost_of(r["usage"])
    lat = [r["latency_ms"] for r in results if r["latency_ms"] > 0]
    _append_cost(run_id, now, "scoring", args.prompt, len(results), tot, lat, elapsed, cost, args.note)
    nn = len(results) or 1
    s = sorted(lat)
    print_summary(met, args.prompt, run_id,
                  "비용 ${:.5f} (1000건 ${:.2f}) · p50 {}ms · {:.1f}s".format(
                      cost, cost / nn * 1000, s[len(s) // 2] if s else 0, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
