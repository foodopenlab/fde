"""IT 문의 분류 태스크 평가 러너.

사용 예:
    ./venv/bin/python eval_runner.py --dry-run
    ./venv/bin/python eval_runner.py --limit 12 --note "스모크 테스트"
    ./venv/bin/python eval_runner.py --note "프롬프트 v3" --difficulty hard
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

PROMPT_SOURCES = {
    "v1": ("llm_cls.py", "SYSTEM_PROMPT"),
    "v2": ("llm_cls_v2.py", "SYSTEM_PROMPT"),
    "v3": ("llm_cls_v3.py", "SYSTEM_PROMPT"),
    "v4": ("llm_cls_v4.py", "SYSTEM_PROMPT"),
    "v5": ("llm_cls_v5.py", "SYSTEM_PROMPT"),
}


def load_prompt(version):
    """프롬프트 상수만 읽어온다.

    llm_cls.py 는 모듈 레벨에서 API를 호출하므로 import 하면 안 된다.
    두 버전 모두 ast 로 상수만 떼어내 부작용 없이 가져온다.
    """
    path, name = PROMPT_SOURCES[version]
    with open(path, encoding="utf-8") as fp:
        tree = ast.parse(fp.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise SystemExit("{} 에서 {} 를 찾을 수 없습니다".format(path, name))

load_dotenv()

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2048

LABELS = ["장애", "권한", "사용법", "기타", "빈값"]
PARSE_FAIL = "(파싱실패)"
MATRIX_LABELS = LABELS + [PARSE_FAIL]
DIFFICULTIES = ["easy", "medium", "hard"]

# Haiku 5.5 단가 (USD per MTok). 프롬프트(=요청의 전체 입력 토큰) 길이로 구간이 갈린다.
# 출처: platform.claude.com/docs/en/about-claude/pricing (2026-11-21 확인)
PRICING = {
    "small": {"in": 0.10, "out": 0.50, "cache_read": 0.01, "cache_write_5m": 0.125},
    "large": {"in": 0.50, "out": 2.50, "cache_read": 0.05, "cache_write_5m": 0.625},
}
LONG_PROMPT_THRESHOLD = 100_000


def cost_of(u):
    """요청 1건의 비용(USD). 구간은 그 요청의 입력 토큰 총합으로 정한다."""
    prompt_tokens = u["input"] + u["cache_read"] + u["cache_write"]
    p = PRICING["large" if prompt_tokens > LONG_PROMPT_THRESHOLD else "small"]
    return (
        u["input"] * p["in"]
        + u["output"] * p["out"]
        + u["cache_read"] * p["cache_read"]
        + u["cache_write"] * p["cache_write_5m"]
    ) / 1_000_000


RESULT_DIR = "eval_results"
RUNS_CSV = os.path.join(RESULT_DIR, "runs.csv")
COST_CSV = os.path.join(RESULT_DIR, "cost.csv")

COST_HEADER = [
    "run_id", "datetime", "task", "prompt_ver", "model", "n",
    "in_tokens", "out_tokens", "cache_read", "cache_write",
    "in_per_item", "out_per_item",
    "p50_ms", "p95_ms", "mean_ms", "wall_sec", "throughput_per_sec",
    "cost_usd", "cost_per_item_usd", "cost_per_1k_usd", "note",
]

RUNS_HEADER = (
    ["run_id", "datetime", "dataset", "n", "model", "prompt_sha256"]
    + ["accuracy", "macro_f1", "weighted_f1"]
    + ["f1_{}".format(label) for label in LABELS]
    + ["acc_easy", "acc_medium", "acc_hard"]
    + ["elapsed_sec", "parse_fail", "note"]
)

PREDICTIONS_HEADER = [
    "id",
    "inquiry",
    "gold",
    "pred",
    "correct",
    "difficulty",
    "rival",
    "latency_ms",
    "raw_output",
]

REQUIRED_FIELDS = ["id", "inquiry", "label", "difficulty", "rival", "rule", "tags"]

# "### 5. 분류" 섹션 헤더. 숫자/점/공백 변형을 조금 허용한다.
SECTION_RE = re.compile(r"^#{1,6}\s*5\s*[.)]?\s*분류\s*$", re.MULTILINE)


# ---------------------------------------------------------------- 데이터 로드


def stratified_pick(rows, n, seed):
    """라벨 비율을 유지하며 n건을 뽑는다.

    --limit 은 id 앞순서를 자르기 때문에 작은 N에서 특정 라벨만 뽑히고,
    support 0 인 라벨의 F1 이 0 으로 들어가 macro-F1 이 왜곡된다.
    빠른 반복 실행에는 이쪽을 쓴다.
    """
    if n >= len(rows):
        return list(rows)
    buckets = {}
    for r in rows:
        buckets.setdefault(r["label"], []).append(r)
    rnd = random.Random(seed)
    for v in buckets.values():
        rnd.shuffle(v)

    total = len(rows)
    picked, order = [], sorted(buckets)
    # 1차: 라벨별 비율 배분(각 라벨 최소 1건)
    for lab in order:
        k = max(1, round(len(buckets[lab]) * n / total))
        picked.extend(buckets[lab][:k])
        buckets[lab] = buckets[lab][k:]
    # 2차: 과부족 보정
    if len(picked) > n:
        rnd.shuffle(picked)
        picked = picked[:n]
    else:
        leftovers = [r for lab in order for r in buckets[lab]]
        rnd.shuffle(leftovers)
        picked.extend(leftovers[: n - len(picked)])
    picked.sort(key=lambda r: str(r["id"]))
    return picked


def load_dataset(path, difficulty=None, limit=None, sample=None, seed=0):
    """JSONL 을 읽고 스키마를 검증한 뒤 (rows, warnings) 를 돌려준다."""
    if not os.path.exists(path):
        raise SystemExit("데이터셋을 찾을 수 없습니다: {}".format(path))

    rows = []
    warnings = []
    seen_ids = set()

    with open(path, "r", encoding="utf-8") as fp:
        for lineno, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise SystemExit("{}행 JSON 파싱 실패: {}".format(lineno, exc))

            missing = [f for f in REQUIRED_FIELDS if f not in row]
            if missing:
                raise SystemExit(
                    "{}행(id={}) 필수 필드 누락: {}".format(
                        lineno, row.get("id"), ", ".join(missing)
                    )
                )
            if row["label"] not in LABELS:
                raise SystemExit(
                    "{}행(id={}) 알 수 없는 label: {!r}".format(
                        lineno, row.get("id"), row["label"]
                    )
                )
            if row["difficulty"] not in DIFFICULTIES:
                raise SystemExit(
                    "{}행(id={}) 알 수 없는 difficulty: {!r}".format(
                        lineno, row.get("id"), row["difficulty"]
                    )
                )
            if not isinstance(row["inquiry"], str) or not row["inquiry"].strip():
                raise SystemExit("{}행(id={}) inquiry 가 비었습니다".format(lineno, row.get("id")))
            if row["id"] in seen_ids:
                warnings.append("id 중복: {}".format(row["id"]))
            seen_ids.add(row["id"])
            if not isinstance(row["tags"], list):
                warnings.append("id={} tags 가 리스트가 아닙니다".format(row["id"]))

            rows.append(row)

    if difficulty:
        rows = [r for r in rows if r["difficulty"] == difficulty]
    rows.sort(key=lambda r: str(r["id"]))
    if sample is not None:
        rows = stratified_pick(rows, sample, seed)
    elif limit is not None:
        rows = rows[:limit]
    return rows, warnings


# ------------------------------------------------------------------- 파싱/호출


def parse_prediction(text):
    """출력 마지막의 `### 5. 분류` 섹션에서 예측 라벨을 뽑아낸다."""
    if not text:
        return PARSE_FAIL

    matches = list(SECTION_RE.finditer(text))
    if not matches:
        return PARSE_FAIL

    body = text[matches[-1].end():]
    # 다음 섹션 헤더가 뒤에 붙어 있으면 잘라낸다.
    nxt = re.search(r"^#{1,6}\s+\S", body, re.MULTILINE)
    if nxt:
        body = body[: nxt.start()]

    body = body.strip()
    if not body:
        return "빈값"

    first = body.splitlines()[0].strip()
    # 마크다운 장식(**, `, -, 따옴표) 제거
    cleaned = first.strip("*`'\"“”‘’ \t-·•").strip()
    if cleaned in LABELS:
        return cleaned
    # 라벨 이름이 한 줄 안에 섞여 있는 경우 구제
    hits = [label for label in LABELS if label in cleaned]
    if len(hits) == 1:
        return hits[0]
    if not cleaned:
        return "빈값"
    return PARSE_FAIL


def _natural_regexes(labels):
    alt = "|".join(labels)
    q_open = "[\"'\u201c\u2018*`\\[\u300c]?"
    q_close = "[\"'\u201d\u2019*`\\]\u300d]?"
    assert_re = re.compile(
        q_open + r"\s*(" + alt + r")\s*" + q_close +
        r"\s*(?:\uc5d0|\uc73c)?\ub85c?\s*"
        r"(?:\ud574\ub2f9|\ubd84\ub958|\ud310\ub2e8|\ubcf4\ub294|\ubd10\uc57c|\uc785\ub2c8\ub2e4|\ub450|\uc5c6)"
    )
    quoted_re = re.compile("[\"'\u201c\u2018*`\u300c]\s*(" + alt + ")\s*[\"'\u201d\u2019*`\u300d]")
    any_re = re.compile("(" + alt + ")")
    return assert_re, quoted_re, any_re


# v1 은 4범주만 안다. v3 는 빈값까지 직접 출력한다.
V1_RES = _natural_regexes(["장애", "권한", "사용법", "기타"])
V3_RES = _natural_regexes(["빈값", "장애", "권한", "사용법", "기타"])
CANNOT_RE = re.compile(r"(분류할 수 없|판단할 수 없|특정할 수 없|알 수 없|확인할 수 없)")


def _parse_natural(text, res):
    """자연어 응답에서 단정 표현 > 따옴표/강조 > 첫 등장 순으로 라벨을 뽑는다."""
    if not text:
        return PARSE_FAIL
    head = text.strip()
    assert_re, quoted_re, any_re = res
    for rx in (assert_re, quoted_re, any_re):
        m = rx.search(head)
        if m:
            return m.group(1)
    if CANNOT_RE.search(head):
        return "빈값"
    return PARSE_FAIL


def parse_prediction_v1(text):
    """v1 전용. 빈값 범주가 프롬프트에 없으므로 라벨 후보에서 제외한다."""
    return _parse_natural(text, V1_RES)


def parse_prediction_v3(text):
    """v3 전용. v1 형식 + 빈값 라벨."""
    return _parse_natural(text, V3_RES)


ACTIVE_PROMPT = None
ACTIVE_PARSER = None


def classify_one(client, row):
    """한 건 호출. 실패 시 1회 재시도하고 그래도 실패하면 (파싱실패)."""
    inquiry = row["inquiry"]
    last_error = None

    for attempt in range(2):
        started = time.time()
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=ACTIVE_PROMPT,
                messages=[{"role": "user", "content": "<문의>\n{}\n</문의>".format(inquiry)}],
            )
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            latency_ms = int((time.time() - started) * 1000)
            u = resp.usage
            usage = {
                "input": u.input_tokens,
                "output": u.output_tokens,
                "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
            }
            return {
                "id": row["id"],
                "inquiry": inquiry,
                "gold": row["label"],
                "pred": ACTIVE_PARSER(text),
                "difficulty": row["difficulty"],
                "rival": row.get("rival"),
                "latency_ms": latency_ms,
                "raw_output": text,
                "usage": usage,
            }
        except Exception as exc:  # noqa: BLE001 - 전체 평가는 계속 진행해야 한다
            last_error = exc
            if attempt == 0:
                time.sleep(2.0)

    sys.stderr.write("[경고] id={} 호출 실패: {}\n".format(row["id"], last_error))
    return {
        "id": row["id"],
        "inquiry": inquiry,
        "gold": row["label"],
        "pred": PARSE_FAIL,
        "difficulty": row["difficulty"],
        "rival": row.get("rival"),
        "latency_ms": 0,
        "raw_output": "API_ERROR: {}".format(last_error),
        "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
    }


def run_predictions(rows, concurrency):
    client = anthropic.Anthropic()
    results = []
    done = 0
    total = len(rows)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(classify_one, client, row) for row in rows]
        for fut in futures:
            results.append(fut.result())
            done += 1
            sys.stderr.write("\r진행 {}/{}".format(done, total))
            sys.stderr.flush()
    sys.stderr.write("\n")
    results.sort(key=lambda r: str(r["id"]))
    return results


# --------------------------------------------------------------------- 메트릭


def _div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def compute_metrics(results):
    for r in results:
        r["correct"] = 1 if r["pred"] == r["gold"] else 0

    n = len(results)
    accuracy = _div(sum(r["correct"] for r in results), n)

    per_label = {}
    for label in LABELS:
        tp = sum(1 for r in results if r["gold"] == label and r["pred"] == label)
        fp = sum(1 for r in results if r["gold"] != label and r["pred"] == label)
        fn = sum(1 for r in results if r["gold"] == label and r["pred"] != label)
        precision = _div(tp, tp + fp)
        recall = _div(tp, tp + fn)
        f1 = _div(2 * precision * recall, precision + recall)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }

    macro_f1 = _div(sum(per_label[l]["f1"] for l in LABELS), len(LABELS))
    total_support = sum(per_label[l]["support"] for l in LABELS)
    weighted_f1 = _div(
        sum(per_label[l]["f1"] * per_label[l]["support"] for l in LABELS), total_support
    )

    acc_by_difficulty = {}
    for diff in DIFFICULTIES:
        subset = [r for r in results if r["difficulty"] == diff]
        acc_by_difficulty[diff] = {
            "n": len(subset),
            "acc": _div(sum(r["correct"] for r in subset), len(subset)),
        }

    confusion = {g: {p: 0 for p in MATRIX_LABELS} for g in MATRIX_LABELS}
    for r in results:
        gold = r["gold"] if r["gold"] in MATRIX_LABELS else PARSE_FAIL
        pred = r["pred"] if r["pred"] in MATRIX_LABELS else PARSE_FAIL
        confusion[gold][pred] += 1

    return {
        "n": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_label": per_label,
        "acc_by_difficulty": acc_by_difficulty,
        "confusion": confusion,
        "parse_fail": sum(1 for r in results if r["pred"] == PARSE_FAIL),
    }


# ------------------------------------------------------------------ 출력/저장


def _display_width(text):
    """한글 등 전각 문자를 2칸으로 계산한 표시 폭."""
    width = 0
    for ch in text:
        width += 2 if ord(ch) > 0x10FF else 1
    return width


def _pad(text, width, align="left"):
    gap = max(0, width - _display_width(text))
    return text + " " * gap if align == "left" else " " * gap + text


def format_confusion_table(confusion):
    head_width = max(_display_width(l) for l in MATRIX_LABELS) + 2
    col_widths = [max(_display_width(l), 5) for l in MATRIX_LABELS]

    lines = []
    header = _pad("gold\\pred", head_width)
    for label, width in zip(MATRIX_LABELS, col_widths):
        header += " " + _pad(label, width, "right")
    lines.append(header)
    lines.append("-" * _display_width(header))

    for gold in MATRIX_LABELS:
        row = _pad(gold, head_width)
        for pred, width in zip(MATRIX_LABELS, col_widths):
            row += " " + _pad(str(confusion[gold][pred]), width, "right")
        lines.append(row)
    return "\n".join(lines)


def print_summary(metrics, results, run_id, prompt_sha, elapsed, note):
    m = metrics
    print()
    print("=" * 72)
    print("run_id      : {}".format(run_id))
    print("model       : {}".format(MODEL))
    print("prompt_sha  : {}".format(prompt_sha))
    print("note        : {}".format(note))
    print("n / elapsed : {} / {:.1f}s".format(m["n"], elapsed))
    print("-" * 72)
    print("accuracy    : {:.4f}".format(m["accuracy"]))
    print("macro-F1    : {:.4f}".format(m["macro_f1"]))
    print("weighted-F1 : {:.4f}".format(m["weighted_f1"]))
    print("parse_fail  : {}".format(m["parse_fail"]))
    print()
    print("[난이도별 정확도]")
    for diff in DIFFICULTIES:
        info = m["acc_by_difficulty"][diff]
        if info["n"]:
            print("  {:<7} n={:<4} acc={:.4f}".format(diff, info["n"], info["acc"]))
        else:
            print("  {:<7} n=0    acc=-".format(diff))

    print()
    print("[라벨별 precision / recall / F1]")
    label_width = max(_display_width(l) for l in LABELS) + 2
    print(
        "  {} {:>9} {:>9} {:>9} {:>8}".format(
            _pad("label", label_width), "precision", "recall", "f1", "support"
        )
    )
    for label in LABELS:
        s = m["per_label"][label]
        print(
            "  {} {:>9.4f} {:>9.4f} {:>9.4f} {:>8}".format(
                _pad(label, label_width),
                s["precision"],
                s["recall"],
                s["f1"],
                s["support"],
            )
        )

    print()
    print("[컨퓨전 매트릭스] (행=gold, 열=pred)")
    print(format_confusion_table(m["confusion"]))

    wrong = [r for r in results if not r["correct"]]
    print()
    print("[오답 목록] 총 {}건 (최대 15건 표시)".format(len(wrong)))
    for r in wrong[:15]:
        snippet = r["inquiry"].replace("\n", " ")[:40]
        print("  {} {}→{} {}".format(r["id"], r["gold"], r["pred"], snippet))
    print("=" * 72)


def write_runs_csv(row):
    os.makedirs(RESULT_DIR, exist_ok=True)
    exists = os.path.exists(RUNS_CSV)
    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        if not exists:
            writer.writerow(RUNS_HEADER)
        writer.writerow(row)


def write_cost_csv(row):
    """비용/속도는 별도 테이블에 append 한다.
    기존 runs.csv 에 컬럼을 덧붙이면 이미 쌓인 행들의 정렬이 깨지므로 run_id 로 조인한다."""
    os.makedirs(RESULT_DIR, exist_ok=True)
    exists = os.path.exists(COST_CSV)
    with open(COST_CSV, "a", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        if not exists:
            w.writerow(COST_HEADER)
        w.writerow(row)


def summarize_cost(results, elapsed):
    tot = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    cost = 0.0
    for r in results:
        u = r.get("usage") or {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        for k in tot:
            tot[k] += u.get(k, 0)
        cost += cost_of(u)
    lat = sorted(r["latency_ms"] for r in results if r["latency_ms"] > 0)
    n = len(results)
    pick = lambda q: lat[min(int(len(lat) * q), len(lat) - 1)] if lat else 0
    return {
        "tot": tot,
        "cost": cost,
        "p50": pick(0.50),
        "p95": pick(0.95),
        "mean": int(sum(lat) / len(lat)) if lat else 0,
        "n": n,
    }


def write_confusion_csv(path, confusion):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["gold\\pred"] + MATRIX_LABELS)
        for gold in MATRIX_LABELS:
            writer.writerow([gold] + [confusion[gold][p] for p in MATRIX_LABELS])


def write_predictions_csv(path, results):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(PREDICTIONS_HEADER)
        for r in results:
            raw = (r["raw_output"] or "").replace("\r\n", "\n").replace("\n", " / ")
            writer.writerow(
                [
                    r["id"],
                    r["inquiry"],
                    r["gold"],
                    r["pred"],
                    r["correct"],
                    r["difficulty"],
                    "" if r["rival"] is None else r["rival"],
                    r["latency_ms"],
                    raw,
                ]
            )


# ------------------------------------------------------------------------ CLI


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="IT 문의 분류 태스크 평가 러너")
    parser.add_argument("--note", help="이번 실험의 변경사항 메모 (CSV에 저장). --dry-run 제외 필수")
    parser.add_argument("--dataset", default="eval_cls.jsonl", help="평가 데이터셋 JSONL 경로")
    parser.add_argument("--limit", type=int, default=None, help="앞에서 N건만 평가 (기본 전체)")
    parser.add_argument("--difficulty", choices=DIFFICULTIES, help="난이도 필터")
    parser.add_argument("--prompt", choices=["v1", "v2", "v3", "v4", "v5"], default="v2",
                        help="평가할 프롬프트 버전 (v1=llm_cls.py, v2=llm_cls_v2.py, v3=llm_cls_v3.py)")
    parser.add_argument("--sample", type=int, default=None,
                        help="라벨 비율을 유지하며 N건 추출 (--limit 보다 우선)")
    parser.add_argument("--seed", type=int, default=0, help="--sample 추출 시드 (기본 0)")
    parser.add_argument("--concurrency", type=int, default=6, help="동시 호출 수 (기본 6)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="API 호출 없이 데이터셋 로드/스키마 검증만 수행",
    )
    args = parser.parse_args(argv)
    if not args.dry_run and not args.note:
        parser.error("--note 는 필수입니다 (--dry-run 제외)")
    if args.concurrency < 1:
        parser.error("--concurrency 는 1 이상이어야 합니다")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 는 1 이상이어야 합니다")
    return args


def main(argv=None):
    args = parse_args(argv)
    global ACTIVE_PROMPT, ACTIVE_PARSER
    ACTIVE_PROMPT = load_prompt(args.prompt)
    ACTIVE_PARSER = {
        "v1": parse_prediction_v1,
        "v3": parse_prediction_v3,
        "v4": parse_prediction_v3,
    }.get(args.prompt, parse_prediction)
    prompt_sha = hashlib.sha256(ACTIVE_PROMPT.encode("utf-8")).hexdigest()[:12]

    rows, warnings = load_dataset(args.dataset, args.difficulty, args.limit, args.sample, args.seed)
    for w in warnings:
        sys.stderr.write("[경고] {}\n".format(w))

    if args.dry_run:
        print("[dry-run] dataset   : {}".format(args.dataset))
        print("[dry-run] model     : {}".format(MODEL))
        print("[dry-run] prompt_sha: {}".format(prompt_sha))
        print("[dry-run] 스키마 검증 통과, 평가 대상 {}건".format(len(rows)))
        counts = {}
        for r in rows:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        print(
            "[dry-run] label 분포 : "
            + ", ".join("{}={}".format(l, counts.get(l, 0)) for l in LABELS)
        )
        diff_counts = {}
        for r in rows:
            diff_counts[r["difficulty"]] = diff_counts.get(r["difficulty"], 0) + 1
        print(
            "[dry-run] 난이도 분포: "
            + ", ".join("{}={}".format(d, diff_counts.get(d, 0)) for d in DIFFICULTIES)
        )
        print("[dry-run] API 호출 없이 종료합니다.")
        return 0

    if not rows:
        raise SystemExit("평가 대상이 0건입니다. --limit/--sample/--difficulty 를 확인하세요.")

    now = datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S")
    print(
        "평가 시작: n={} model={} concurrency={} prompt_sha={}".format(
            len(rows), MODEL, args.concurrency, prompt_sha
        )
    )

    started = time.time()
    results = run_predictions(rows, args.concurrency)
    elapsed = time.time() - started

    metrics = compute_metrics(results)

    os.makedirs(RESULT_DIR, exist_ok=True)
    confusion_path = os.path.join(RESULT_DIR, "{}_confusion.csv".format(run_id))
    predictions_path = os.path.join(RESULT_DIR, "{}_predictions.csv".format(run_id))
    write_confusion_csv(confusion_path, metrics["confusion"])
    write_predictions_csv(predictions_path, results)

    write_runs_csv(
        [
            run_id,
            now.replace(microsecond=0).isoformat(),
            args.dataset,
            metrics["n"],
            MODEL,
            prompt_sha,
            "{:.4f}".format(metrics["accuracy"]),
            "{:.4f}".format(metrics["macro_f1"]),
            "{:.4f}".format(metrics["weighted_f1"]),
        ]
        + ["{:.4f}".format(metrics["per_label"][l]["f1"]) for l in LABELS]
        + [
            "{:.4f}".format(metrics["acc_by_difficulty"][d]["acc"])
            for d in DIFFICULTIES
        ]
        + [
            "{:.1f}".format(elapsed),
            metrics["parse_fail"],
            args.note,
        ]
    )

    cs = summarize_cost(results, elapsed)
    n = cs["n"] or 1
    write_cost_csv([
        run_id,
        now.replace(microsecond=0).isoformat(),
        "classification",
        args.prompt,
        MODEL,
        cs["n"],
        cs["tot"]["input"], cs["tot"]["output"],
        cs["tot"]["cache_read"], cs["tot"]["cache_write"],
        "{:.1f}".format(cs["tot"]["input"] / n),
        "{:.1f}".format(cs["tot"]["output"] / n),
        cs["p50"], cs["p95"], cs["mean"],
        "{:.1f}".format(elapsed),
        "{:.2f}".format(n / elapsed if elapsed else 0),
        "{:.6f}".format(cs["cost"]),
        "{:.6f}".format(cs["cost"] / n),
        "{:.4f}".format(cs["cost"] / n * 1000),
        args.note,
    ])
    print("\n[비용/속도] in {} · out {} 토큰 · ${:.5f} (건당 ${:.6f}, 1000건 ${:.2f})".format(
        cs["tot"]["input"], cs["tot"]["output"], cs["cost"], cs["cost"] / n, cs["cost"] / n * 1000))
    print("           지연 p50 {}ms · p95 {}ms · 처리율 {:.2f}건/초".format(
        cs["p50"], cs["p95"], n / elapsed if elapsed else 0))

    print_summary(metrics, results, run_id, prompt_sha, elapsed, args.note)
    print()
    print("저장 완료:")
    print("  {}".format(RUNS_CSV))
    print("  {}".format(confusion_path))
    print("  {}".format(predictions_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
