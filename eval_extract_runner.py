"""IT 문의 정보추출(extraction) 태스크 평가 러너.

분류 러너(eval_runner.py)의 구조·CSV 규약을 그대로 따른다. eval_runner.py 는 건드리지 않는다.

사용 예:
    ./venv/bin/python eval_extract_runner.py --dry-run
    ./venv/bin/python eval_extract_runner.py --prompt v1 --sample 8 --note "스모크"
    ./venv/bin/python eval_extract_runner.py --prompt v2 --note "v2 전체"

README 대신 남기는 설계 메모
----------------------------
1) 프롬프트 로딩: v1(llm_extract.py) / v2(llm_extract_v2.py) 모두 모듈 레벨에서
   anthropic.Anthropic() 생성과 API 호출을 하므로 **import 하지 않는다.**
   eval_runner.py 와 동일하게 ast 로 상수 노드만 떼어내 읽는다(부작용 0).

2) v2 호출의 <분류> 블록 고정:
   v2 프롬프트(EXTRACT_SYSTEM_PROMPT)는 원래 chaining 2단계용이라 앞 단계 분류 결과를
   <분류> 블록으로 받는다. 이 평가는 **추출 단계만** 측정하는 것이 목적이므로,
   분류 단계를 거치지 않고 user 메시지를 항상
       "<분류>빈값</분류>\\n<문의>\\n{inquiry}\\n</문의>"
   로 고정한다. 분류기의 정확도(상류 오차)가 추출 점수에 섞여 들어가는 것을 막기 위한 선택이며,
   v2 프롬프트 자체도 "`기타` 또는 빈값: 추가 힌트 없이 원문만 보고 판단하세요"라고 규정하므로
   빈값은 프롬프트가 정의한 정상 입력이다. 대신 v2가 분류 힌트에서 얻는 이득은 측정되지 않는다.

3) v1 파서의 다중 후보 해소는 "부재 우선(prefer-absence)":
   한 필드에 여러 후보가 잡히면(예: "운영체제는 맥북이라고만 되어 있어 구체적인 OS 버전은
   문의에 없습니다") 그중 하나라도 `없음` 주장이면 `없음`으로 본다. 모델이 값을 말하다가
   스스로 철회·유보하는 패턴이 자연어 응답에서 압도적으로 많기 때문이다.
   반대 방향 오류("A입니다. 그 외 정보는 없습니다")는 과소평가될 수 있다 → 한계로 기록.

4) CSV 의 trap_* 컬럼은 해당 trap 부분집합의 **exact_all** 이다(난이도 컬럼과 동일 기준).
   함정이 노리는 필드만 본 정확도는 콘솔에 함께 출력한다.

5) CSV 의 parse_fail 은 **필드 단위** 파싱 실패 건수(최대 3*n)다.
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
    "v1": ("llm_extract.py", "SYSTEM_PROMPT"),
    "v2": ("llm_extract_v2.py", "EXTRACT_SYSTEM_PROMPT"),
}


def load_prompt(version):
    """프롬프트 상수만 읽어온다.

    llm_extract.py / llm_extract_v2.py 는 모듈 레벨에서 API를 호출하므로 import 하면 안 된다.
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

# 비용·속도 계측은 분류 러너와 동일한 단가·스키마를 쓴다 (중복 정의 방지).
from eval_runner import COST_CSV, COST_HEADER, cost_of  # noqa: E402
MAX_TOKENS = 2048

PARSE_FAIL = "(파싱실패)"
NONE = "없음"

FIELDS = ["asset_id", "os", "symptom"]
FIELD_KO = {"asset_id": "asset_id", "os": "os", "symptom": "증상"}

DIFFICULTIES = ["easy", "medium", "hard"]
TRAPS = ["device_os", "desc_asset", "id_confuse", "no_symptom", "cause"]
# 함정이 주로 노리는 필드 (콘솔 보조 지표용)
TRAP_TARGET = {
    "device_os": "os",
    "desc_asset": "asset_id",
    "id_confuse": "asset_id",
    "no_symptom": "symptom",
    "cause": "symptom",
}

RESULT_DIR = "eval_results"
RUNS_CSV = os.path.join(RESULT_DIR, "extract_runs.csv")

RUNS_HEADER = [
    "run_id", "datetime", "dataset", "n", "model", "prompt_ver", "prompt_sha256",
    "exact_all", "macro_field_acc",
    "acc_asset_id", "acc_os", "acc_symptom",
    "acc_easy", "acc_medium", "acc_hard",
    "trap_device_os", "trap_desc_asset", "trap_id_confuse", "trap_no_symptom", "trap_cause",
    "elapsed_sec", "parse_fail", "note",
]

PREDICTIONS_HEADER = [
    "id", "inquiry", "difficulty", "trap",
    "gold_asset_id", "pred_asset_id", "ok_asset_id",
    "gold_os", "pred_os", "ok_os",
    "gold_symptom", "pred_symptom", "ok_symptom",
    "exact_all", "latency_ms", "raw_output",
]

ERRORS_HEADER = ["id", "trap", "difficulty", "field", "gold", "pred", "inquiry"]

REQUIRED_FIELDS = ["id", "inquiry", "gold", "os_accept", "symptom_keywords", "difficulty", "trap"]


# --------------------------------------------------------------- 정규화 / 채점

# `없음` 동의어. 공백 제거·소문자화 뒤 비교한다.
NONE_FORMS = {
    "없음", "없습니다", "없다", "없고", "없으며", "없어요", "없네요", "해당없음", "해당사항없음",
    "미상", "알수없음", "알수없습니다", "확인불가", "확인할수없음", "모름", "불명",
    "none", "n/a", "na", "null", "-", "--", "없",
}

_PUNCT_EDGE = " \t\r\n*`'\"“”‘’()[]<>「」『』.,，。·;:：!?•-–—"


def _squash(value):
    """공백 전부 제거 + 소문자화 + 양끝 장식문자 제거."""
    if value is None:
        return ""
    v = str(value).strip().strip(_PUNCT_EDGE)
    v = re.sub(r"\s+", "", v).lower()
    return v.strip(".,，。·;:!?")


def is_none_form(value):
    """`없음` 계열 표기인지."""
    if value is None or value == PARSE_FAIL:
        return False
    # `-` 류는 _squash 의 양끝 장식문자 제거로 사라지므로 먼저 본다.
    if str(value).strip() in {"-", "--", "–", "—", "·", "N/A", "n/a"}:
        return True
    return _squash(value) in NONE_FORMS


def norm_asset(value):
    """asset_id 비교용 정규화: 공백 제거·대문자화, `AST 7781` -> `AST-7781`."""
    if value is None:
        return ""
    v = str(value).strip().strip(_PUNCT_EDGE)
    v = v.replace("_", "-").replace("–", "-").replace("—", "-")
    v = re.sub(r"\s+", " ", v).upper()
    m = re.match(r"^([A-Z]{1,8})[\s\-]*(\d{2,})$", v)
    if m:
        return "{}-{}".format(m.group(1), m.group(2))
    return v.replace(" ", "")


def norm_os(value):
    """os 비교용 정규화: 소문자화 + 공백 1칸 정규화."""
    if value is None:
        return ""
    v = str(value).strip().strip(_PUNCT_EDGE)
    v = re.sub(r"\s+", " ", v).lower()
    return v


def score_asset(pred, gold):
    if pred == PARSE_FAIL:
        return False
    if is_none_form(gold):
        return is_none_form(pred)
    if is_none_form(pred):
        return False
    return norm_asset(pred) == norm_asset(gold)


def score_os(pred, gold, os_accept):
    if pred == PARSE_FAIL:
        return False
    accept = [a for a in (os_accept or [])] or [gold]
    if is_none_form(gold):
        # os_accept 가 ["없음"] 이므로 `없음` 동의어 전부 허용
        return is_none_form(pred)
    if is_none_form(pred):
        return False
    npred = norm_os(pred)
    if any(npred == norm_os(a) for a in accept):
        return True
    # [s2] 포함 허용: "리눅스 (배포판·버전 미상)" 처럼 정답 표기 + 부연설명은 정답.
    # 단, 정답 표기를 뺀 나머지에 숫자가 있으면 오답 — 원문에 없는 버전을 지어낸 경우
    # (gold "윈도우" 인데 pred "윈도우 10") 를 막기 위함.
    for a in accept:
        na = norm_os(a)
        m = re.search(r"(?<![0-9a-z가-힣])" + re.escape(na) + r"(?![0-9a-z.])", npred)
        if m and not re.search(r"\d", npred[:m.start()] + npred[m.end():]):
            return True
    return False


# ---------------------------------------------------- 증상 의미 판정 (s2, LLM judge)

SCORER_VER = "s2"
JUDGE_CACHE_PATH = os.path.join("eval_results", "extract_judge_cache.jsonl")
JUDGE_SYSTEM = """당신은 IT 문의 정보추출 결과를 채점하는 심사관입니다.
<문의>와 모델이 추출한 <추출된_증상>이 주어집니다.

추출된 증상이 문의에 적힌 장애 증상과 같은 내용을 가리키면 "정답"입니다.
- 표현이 달라도 뜻이 같으면 정답입니다. (예: "너무 느립니다" ↔ "속도 저하")
- 문의에 없는 사실을 덧붙였거나, 증상이 아닌 다른 내용(요청사항, 메타 설명, 문장 조각)이면 "오답"입니다.
- 원문 증상의 일부만 담았더라도 핵심 문제가 맞으면 정답입니다.

답은 "정답" 또는 "오답" 한 단어로만 하세요."""

_judge_cache = None
_judge_client = None
JUDGE_USAGE = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "calls": 0}


def _load_judge_cache():
    global _judge_cache
    if _judge_cache is None:
        _judge_cache = {}
        if os.path.exists(JUDGE_CACHE_PATH):
            with open(JUDGE_CACHE_PATH, encoding="utf-8") as fp:
                for line in fp:
                    if line.strip():
                        d = json.loads(line)
                        _judge_cache[(d["inquiry"], d["pred"])] = d["ok"]
    return _judge_cache


def judge_symptom(inquiry, pred):
    """키워드 매칭에 실패한 증상 예측을 Haiku 로 의미 판정. 결과는 파일에 캐시한다."""
    global _judge_client
    cache = _load_judge_cache()
    key = (inquiry, str(pred))
    if key in cache:
        return cache[key]
    if _judge_client is None:
        _judge_client = anthropic.Anthropic()
    resp = _judge_client.messages.create(
        model=MODEL, max_tokens=10, system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content":
                   "<문의>\n{}\n</문의>\n<추출된_증상>\n{}\n</추출된_증상>".format(inquiry, pred)}],
    )
    JUDGE_USAGE["input"] += resp.usage.input_tokens
    JUDGE_USAGE["output"] += resp.usage.output_tokens
    JUDGE_USAGE["calls"] += 1
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    ok = text.startswith("정답")
    cache[key] = ok
    os.makedirs(os.path.dirname(JUDGE_CACHE_PATH), exist_ok=True)
    with open(JUDGE_CACHE_PATH, "a", encoding="utf-8") as fp:
        fp.write(json.dumps({"inquiry": inquiry, "pred": str(pred), "ok": ok, "judge_raw": text},
                            ensure_ascii=False) + "\n")
    return ok


def score_symptom(pred, gold_has, keyword_groups, inquiry=None):
    """증상 채점.

    gold False -> 예측이 `없음` 계열이어야 정답(뭐라도 적으면 날조).
    gold True  -> `없음` 계열이면 누락(오답). 모든 any-of 키워드 그룹을 충족하면 정답.
                  [s2] 키워드가 빗나가면 inquiry 가 주어진 경우 LLM 의미 판정으로 넘긴다.
    """
    if pred == PARSE_FAIL:
        return False
    pred_none = is_none_form(pred)
    if not gold_has:
        return pred_none
    if pred_none:
        return False
    low = str(pred).lower()
    for group in (keyword_groups or []):
        if not any(str(kw).lower() in low for kw in group):
            return judge_symptom(inquiry, pred) if inquiry is not None else False
    return True


# ------------------------------------------------------- v2 파싱 (마크다운 5섹션)

V2_SECTION_RE = re.compile(r"^#{1,6}\s*5\s*[.)]?\s*추출\s*결과\s*\**\s*$", re.MULTILINE)
V2_NEXT_HEAD_RE = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)

V2_LINE_RES = {
    "asset_id": re.compile(
        r"^[ \t]*[-*•]?[ \t]*\**[ \t]*(?:asset[_ \-]?id|자산\s*번호)[ \t]*\**[ \t]*[:：][ \t]*(.*)$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "os": re.compile(
        r"^[ \t]*[-*•]?[ \t]*\**[ \t]*(?:os|운영\s*체제)[ \t]*\**[ \t]*[:：][ \t]*(.*)$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "symptom": re.compile(
        r"^[ \t]*[-*•]?[ \t]*\**[ \t]*(?:증상|symptom)[ \t]*\**[ \t]*[:：][ \t]*(.*)$",
        re.IGNORECASE | re.MULTILINE,
    ),
}

# `- **asset_id**: 값 — 이유` 형태의 뒤쪽 이유를 떼어낸다(섹션3 폴백 대비).
V2_REASON_RE = re.compile(r"\s+[—–]\s+.*$")


def _clean_value(raw):
    v = (raw or "").strip()
    v = V2_REASON_RE.sub("", v)
    v = v.strip().strip("*`").strip()
    v = v.strip("\"'“”‘’").strip()
    return v.strip()


def parse_v2(text):
    """출력 마지막 `### 5. 추출 결과` 섹션에서 세 필드를 뽑는다.

    섹션을 못 찾으면 전체 텍스트에서 각 필드의 **마지막** 불릿을 쓴다
    (섹션3 `항목별 판정` 보다 섹션5 가 뒤에 오므로 마지막이 결과값).
    """
    out = {f: PARSE_FAIL for f in FIELDS}
    if not text:
        return out

    bodies = []
    matches = list(V2_SECTION_RE.finditer(text))
    if matches:
        body = text[matches[-1].end():]
        nxt = V2_NEXT_HEAD_RE.search(body)
        if nxt:
            body = body[: nxt.start()]
        bodies.append(body)
    bodies.append(text)  # 폴백: 전체 텍스트

    for field in FIELDS:
        for body in bodies:
            found = V2_LINE_RES[field].findall(body)
            values = [_clean_value(v) for v in found]
            values = [v for v in values if v]
            if values:
                out[field] = values[-1]
                break
    return out


# --------------------------------------------------- v1 파싱 (자연어 한 문단)

# 라벨 패턴. `os` 는 macOS/iOS 안에 박히지 않도록 영문 경계를 직접 본다.
LABEL_RES = {
    "asset_id": re.compile(
        r"asset[_ \-]?id"
        r"|자산\s*(?:식별\s*)?(?:번호|번|아이디|id)"
        r"|(?:장비|기기)\s*(?:번호|아이디|id)",
        re.IGNORECASE,
    ),
    "os": re.compile(
        r"(?<![A-Za-z])os(?![A-Za-z])"
        r"|운영\s*체제"
        r"|운영\s*시스템",
        re.IGNORECASE,
    ),
    "symptom": re.compile(r"증상|문제\s*현상|발생\s*(?:중인)?\s*현상"),
}

# 라벨 사이가 이것만으로 이어져 있으면 같은 그룹(= 같은 설명을 공유)으로 본다.
GLUE_RE = re.compile(r"^[\s,，·/、()\[\]ㆍ:：]*(?:와|과|및|그리고|또는|이나|나)?[\s,，·/、()\[\]:：]*$")

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

LEAD_PUNCT_RE = re.compile(r"^[\s)(\]\[:：\-–—*`\"'“”‘’,，·/、]+")
LEAD_NOUN_RE = re.compile(r"^(?:정보|버전|값|항목|내용|이름|번호|부분|쪽|관련)\s*")
LEAD_PARTICLE_RE = re.compile(r"^[은는이가도와과의를을]\s*")

# 메타(정보 부재) 표현 — 세 필드 공통
META_ABSENCE_RE = re.compile(r"(?:명시|언급|기재|서술|제공|기술|적혀|쓰여)[^.]{0,14}?(?:않|없|아니|불가)")
META_ABSENCE2_RE = re.compile(
    r"문의[에는\s]{0,3}[^.]{0,14}?없"
    r"|원문[에는\s]{0,3}[^.]{0,14}?없"
    r"|내용[에는\s]{0,3}[^.]{0,14}?없"
    r"|해당\s*(?:사항\s*)?없"
    r"|(?:증상|문제|현상|정보|항목|값)[은는이가도]{0,2}\s*없"
)
# 선두 15자 안에서만 부재로 인정 (증상 서술의 `~지 않습니다` 와 구분)
NEAR_ABSENCE_RE = re.compile(
    r"확인[할되][^.]{0,6}없|확인되지\s*않|알\s*수\s*없|파악[^.]{0,6}없|특정[^.]{0,6}없"
    r"|나와\s*있지\s*않|나타나\s*있지\s*않|주어지지\s*않|드러나지\s*않|모르|모름|미상|불명"
)
# asset_id / os 전용 추가 부재 표현 (값 자체에 `없/않` 이 들어갈 일이 없으므로 넓게 본다)
WIDE_ABSENCE_RE = re.compile(r"없|않|아니|모르|미상|불명|unknown|not\s+(?:provided|specified|mentioned)",
                             re.IGNORECASE)

ASSET_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2,6})\s?[-_]?\s?(\d{3,})(?![0-9])")

# 값의 끝을 끊는 어미/구두점. `14.5` `22.04` 처럼 숫자 사이 점은 끊지 않는다.
VALUE_END_RE = re.compile(
    r"입니다|이고요|이고|이며|이라고|라고|이라는|라는|인\s|이라|로\s|으로\s|를\s쓰|을\s쓰"
    r"|,|，|;|/|\)|\]|\.(?!\d)|\n"
)


def _strip_lead(segment):
    """라벨 뒤에 붙는 구두점/수식명사/조사 하나를 떼어낸다.

    조사는 **한 번만** 떼야 한다. 반복하면 "증상은 와이파이가 ..." 가
    `은`(조사) -> `와`(조사) -> `이`(조사) 로 연쇄 삭제되어 "파이가 ..." 가 된다.
    (v1 스모크에서 실제로 잡힌 버그)
    """
    s = LEAD_PUNCT_RE.sub("", segment)
    s = LEAD_NOUN_RE.sub("", s)
    s = LEAD_PUNCT_RE.sub("", s)
    s = LEAD_PARTICLE_RE.sub("", s, count=1)
    s = LEAD_PUNCT_RE.sub("", s)
    return s.strip()


def _is_absence(segment, field):
    """부재(=`없음`) 주장인지.

    메타 표현(명시/언급되지 않음, 문의에 없음 ...)은 세 필드 공통으로 전 구간에서 본다.
    `확인할 수 없 / 알 수 없` 류는 증상 서술("~지 않습니다")과 섞이기 쉬워
    **증상에서만** 세그먼트 선두 15자로 제한한다.
    (예: "증상은 외장 하드가 탐색기에 나타나지 않는다" -> 부재 아님)
    """
    s = _strip_lead(segment)
    if not s:
        return False
    if is_none_form(s.split()[0] if s.split() else s):
        return True
    if re.match(r"^(?:없|미상|불명|모름|모르|해당\s*없|none|n/?a|-)", s, re.IGNORECASE):
        return True
    if META_ABSENCE_RE.search(s) or META_ABSENCE2_RE.search(s):
        return True
    if field == "symptom":
        return bool(NEAR_ABSENCE_RE.search(s[:15]))
    return bool(NEAR_ABSENCE_RE.search(s))


def _extract_value(segment):
    """세그먼트에서 값 부분만 끊어낸다."""
    s = _strip_lead(segment)
    m = VALUE_END_RE.search(s)
    if m:
        s = s[: m.start()]
    return s.strip().strip(_PUNCT_EDGE).strip()


def _mark_groups(sentence):
    """문장 안의 라벨 위치를 찾아, 접속사로만 이어진 라벨들을 한 그룹으로 묶는다.

    반환: [(fields:set, seg_start, group_end_index)] — 세그먼트는 그룹 끝 ~ 다음 그룹 시작.
    """
    marks = []
    for field, rx in LABEL_RES.items():
        for m in rx.finditer(sentence):
            marks.append((m.start(), m.end(), field))
    if not marks:
        return []
    marks.sort(key=lambda t: (t[0], t[1]))

    # 같은 구간에 겹친 라벨(예: `자산 ID` 와 `asset_id` 가 중첩) 정리
    pruned = []
    for start, end, field in marks:
        if pruned and start < pruned[-1][1] and field == pruned[-1][2]:
            pruned[-1] = (pruned[-1][0], max(end, pruned[-1][1]), field)
            continue
        pruned.append((start, end, field))

    groups = []
    for start, end, field in pruned:
        if groups:
            gap = sentence[groups[-1]["end"]: start]
            if GLUE_RE.match(gap):
                groups[-1]["fields"].add(field)
                groups[-1]["end"] = max(groups[-1]["end"], end)
                continue
        groups.append({"fields": {field}, "start": start, "end": end})

    out = []
    for i, g in enumerate(groups):
        seg_end = groups[i + 1]["start"] if i + 1 < len(groups) else len(sentence)
        out.append({
            "fields": g["fields"],
            "segment": sentence[g["end"]: seg_end],   # 라벨 뒤 ~ 다음 라벨그룹 앞
            "tail": sentence[g["end"]:],              # 라벨 뒤 ~ 문장 끝
            "before": sentence[: g["start"]],         # 문장 시작 ~ 라벨 앞
        })
    return out


def _resolve(cands):
    """후보 해소: 파싱실패는 버리고, 부재 주장이 하나라도 있으면 `없음`(설계 메모 3)."""
    real = [c for c in cands if c != PARSE_FAIL]
    if not real:
        return PARSE_FAIL if cands else PARSE_FAIL
    for c in real:
        if is_none_form(c):
            return NONE
    return real[0]


def parse_v1(text):
    """자연어 한 문단에서 세 필드를 뽑는다.

    문장 -> 라벨 그룹 -> 세그먼트로 쪼갠 뒤, 세그먼트가 접속사뿐이면
    문장 끝까지로 확장한다(`asset_id와 os는 언급되어 있지 않아...` 대응).
    """
    out = {f: PARSE_FAIL for f in FIELDS}
    if not text:
        return out

    cands = {f: [] for f in FIELDS}
    for sentence in SENT_SPLIT_RE.split(text):
        if not sentence.strip():
            continue
        for group in _mark_groups(sentence):
            # 세그먼트가 사실상 비었으면(= 접속사/괄호뿐) 문장 끝까지 본다.
            seg = group["segment"] if _strip_lead(group["segment"]) else group["tail"]
            for field in group["fields"]:
                cands[field].append(_parse_field(seg, field, group["before"]))

    for field in FIELDS:
        out[field] = _resolve([c for c in cands[field] if c is not None])
    return out


# 값이 라벨 앞에 오는 형태("nb-2024 노트북이 asset_id로 보이며", "윈도우 11이 운영체제입니다")
TRAIL_PARTICLE_RE = re.compile(r"[은는이가도와과의를을로]\s*$")
BEFORE_SPLIT_RE = re.compile(r"[,，.;:·/()\n]|이고|이며|그리고|또는|지만")
BEFORE_NOISE_RE = re.compile(r"^(?:문의에서|문의에는|문의의|원문에서|원문의|여기서|해당|추출한|정리하면)\s*")


def _backward_value(before):
    chunk = BEFORE_SPLIT_RE.split(before)[-1].strip()
    chunk = BEFORE_NOISE_RE.sub("", chunk).strip()
    chunk = TRAIL_PARTICLE_RE.sub("", chunk).strip()
    return chunk.strip(_PUNCT_EDGE).strip()


def _parse_field(segment, field, before=""):
    if field == "asset_id":
        if _is_absence(segment, field):
            return NONE
        m = ASSET_TOKEN_RE.search(segment)
        if m:
            return "{}-{}".format(m.group(1).upper(), m.group(2))
        if WIDE_ABSENCE_RE.search(_strip_lead(segment)[:20]):
            return NONE
        value = _extract_value(segment)
        if not value:
            # 라벨 앞에 값이 오는 형태를 구제한다 (같은 문장의 마지막 자산번호 토큰).
            back = list(ASSET_TOKEN_RE.finditer(before or ""))
            if back:
                return "{}-{}".format(back[-1].group(1).upper(), back[-1].group(2))
            return PARSE_FAIL
        if is_none_form(value):
            return NONE
        # 숫자가 전혀 없는 자산번호는 값으로 보기 어렵다 -> 파싱실패로 남겨 통계에 드러낸다.
        if not re.search(r"\d", value):
            back = list(ASSET_TOKEN_RE.finditer(before or ""))
            if back:
                return "{}-{}".format(back[-1].group(1).upper(), back[-1].group(2))
            return PARSE_FAIL
        return value

    if field == "os":
        if _is_absence(segment, field):
            return NONE
        value = _extract_value(segment)
        if not value:
            value = _backward_value(before)
        if not value:
            return PARSE_FAIL
        if is_none_form(value) or WIDE_ABSENCE_RE.search(value):
            return NONE
        return value

    # symptom
    if _is_absence(segment, field):
        return NONE
    value = _strip_lead(segment).strip().strip(_PUNCT_EDGE).strip()
    if not value:
        value = _backward_value(before)
    if not value:
        return PARSE_FAIL
    if is_none_form(value):
        return NONE
    return value


PARSERS = {"v1": parse_v1, "v2": parse_v2}


# ---------------------------------------------------------------- 데이터 로드


def stratified_pick(rows, n, seed):
    """trap 비율을 유지하며 n건을 뽑는다 (null 은 'none' 버킷)."""
    if n >= len(rows):
        return list(rows)
    buckets = {}
    for r in rows:
        buckets.setdefault(str(r.get("trap")), []).append(r)
    rnd = random.Random(seed)
    for v in buckets.values():
        rnd.shuffle(v)

    total = len(rows)
    picked, order = [], sorted(buckets)
    for key in order:
        k = max(1, round(len(buckets[key]) * n / total))
        picked.extend(buckets[key][:k])
        buckets[key] = buckets[key][k:]
    if len(picked) > n:
        rnd.shuffle(picked)
        picked = picked[:n]
    else:
        leftovers = [r for key in order for r in buckets[key]]
        rnd.shuffle(leftovers)
        picked.extend(leftovers[: n - len(picked)])
    picked.sort(key=lambda r: str(r["id"]))
    return picked


def load_dataset(path, difficulty=None, trap=None, limit=None, sample=None, seed=0):
    """JSONL 을 읽고 스키마를 검증한 뒤 (rows, warnings) 를 돌려준다."""
    if not os.path.exists(path):
        raise SystemExit("데이터셋을 찾을 수 없습니다: {}".format(path))

    rows, warnings, seen_ids = [], [], set()

    with open(path, "r", encoding="utf-8") as fp:
        for lineno, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise SystemExit("{}행 JSON 파싱 실패: {}".format(lineno, exc))

            def fail(msg):
                raise SystemExit("{}행(id={}) {}".format(lineno, row.get("id"), msg))

            missing = [f for f in REQUIRED_FIELDS if f not in row]
            if missing:
                fail("필수 필드 누락: {}".format(", ".join(missing)))
            if not isinstance(row["inquiry"], str) or not row["inquiry"].strip():
                fail("inquiry 가 비었습니다")
            gold = row["gold"]
            if not isinstance(gold, dict):
                fail("gold 가 객체가 아닙니다")
            for key in ("asset_id", "os", "symptom"):
                if key not in gold:
                    fail("gold.{} 누락".format(key))
            if not isinstance(gold["symptom"], bool):
                fail("gold.symptom 이 bool 이 아닙니다: {!r}".format(gold["symptom"]))
            if row["difficulty"] not in DIFFICULTIES:
                fail("알 수 없는 difficulty: {!r}".format(row["difficulty"]))
            if row["trap"] is not None and row["trap"] not in TRAPS:
                fail("알 수 없는 trap: {!r}".format(row["trap"]))
            if not isinstance(row["os_accept"], list) or not row["os_accept"]:
                fail("os_accept 가 비었거나 리스트가 아닙니다")
            if not all(isinstance(a, str) for a in row["os_accept"]):
                fail("os_accept 에 문자열이 아닌 값이 있습니다")
            if not isinstance(row["symptom_keywords"], list):
                fail("symptom_keywords 가 리스트가 아닙니다")
            for group in row["symptom_keywords"]:
                if not isinstance(group, list) or not group:
                    fail("symptom_keywords 의 그룹이 비었거나 리스트가 아닙니다")
                if not all(isinstance(k, str) and k for k in group):
                    fail("symptom_keywords 그룹에 빈/비문자열 키워드가 있습니다")

            if row["id"] in seen_ids:
                warnings.append("id 중복: {}".format(row["id"]))
            seen_ids.add(row["id"])
            if not any(norm_os(gold["os"]) == norm_os(a) for a in row["os_accept"]):
                warnings.append(
                    "id={} gold.os({!r}) 가 os_accept 에 없습니다".format(row["id"], gold["os"])
                )
            if gold["symptom"] and not row["symptom_keywords"]:
                warnings.append("id={} symptom=true 인데 symptom_keywords 가 비었습니다".format(row["id"]))
            if not gold["symptom"] and row["symptom_keywords"]:
                warnings.append("id={} symptom=false 인데 symptom_keywords 가 있습니다".format(row["id"]))

            rows.append(row)

    if difficulty:
        rows = [r for r in rows if r["difficulty"] == difficulty]
    if trap:
        rows = [r for r in rows if str(r.get("trap")) == trap]
    rows.sort(key=lambda r: str(r["id"]))
    if sample is not None:
        rows = stratified_pick(rows, sample, seed)
    elif limit is not None:
        rows = rows[:limit]
    return rows, warnings


# ------------------------------------------------------------------- 호출

ACTIVE_PROMPT = None
ACTIVE_PARSER = None
ACTIVE_VERSION = None


def build_user_message(inquiry):
    """v2 는 <분류> 블록을 빈값으로 고정한다 (설계 메모 2)."""
    if ACTIVE_VERSION == "v2":
        return "<분류>빈값</분류>\n<문의>\n{}\n</문의>".format(inquiry)
    return "<문의>\n{}\n</문의>".format(inquiry)


def extract_one(client, row):
    """한 건 호출. 실패 시 1회 재시도하고 그래도 실패하면 전 필드 (파싱실패)."""
    inquiry = row["inquiry"]
    last_error = None

    for attempt in range(2):
        started = time.time()
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=ACTIVE_PROMPT,
                messages=[{"role": "user", "content": build_user_message(inquiry)}],
            )
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            latency_ms = int((time.time() - started) * 1000)
            _u = resp.usage
            _usage = {
                "input": _u.input_tokens,
                "output": _u.output_tokens,
                "cache_read": getattr(_u, "cache_read_input_tokens", 0) or 0,
                "cache_write": getattr(_u, "cache_creation_input_tokens", 0) or 0,
            }
            try:
                pred = ACTIVE_PARSER(text)
            except Exception as exc:  # noqa: BLE001 - 파서 버그로 평가가 죽으면 안 된다
                sys.stderr.write("\n[경고] id={} 파서 예외: {}\n".format(row["id"], exc))
                pred = {f: PARSE_FAIL for f in FIELDS}
            return {"row": row, "pred": pred, "latency_ms": latency_ms,
                    "raw_output": text, "usage": _usage}
        except Exception as exc:  # noqa: BLE001 - 전체 평가는 계속 진행해야 한다
            last_error = exc
            if attempt == 0:
                time.sleep(2.0)

    sys.stderr.write("\n[경고] id={} 호출 실패: {}\n".format(row["id"], last_error))
    return {
        "row": row,
        "pred": {f: PARSE_FAIL for f in FIELDS},
        "latency_ms": 0,
        "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
        "raw_output": "API_ERROR: {}".format(last_error),
    }


def run_predictions(rows, concurrency):
    client = anthropic.Anthropic()
    results, done, total = [], 0, len(rows)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(extract_one, client, row) for row in rows]
        for fut in futures:
            results.append(fut.result())
            done += 1
            sys.stderr.write("\r진행 {}/{}".format(done, total))
            sys.stderr.flush()
    sys.stderr.write("\n")
    results.sort(key=lambda r: str(r["row"]["id"]))
    return results


# --------------------------------------------------------------------- 메트릭


def _div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def gold_display(row, field):
    gold = row["gold"]
    if field == "symptom":
        if not gold["symptom"]:
            return NONE
        groups = " & ".join("(" + "|".join(g) + ")" for g in row["symptom_keywords"])
        return "있음 {}".format(groups)
    return str(gold["asset_id" if field == "asset_id" else "os"])


def compute_metrics(results):
    for item in results:
        row, pred = item["row"], item["pred"]
        gold = row["gold"]
        ok = {
            "asset_id": score_asset(pred["asset_id"], gold["asset_id"]),
            "os": score_os(pred["os"], gold["os"], row["os_accept"]),
            "symptom": score_symptom(pred["symptom"], gold["symptom"], row["symptom_keywords"],
                                     inquiry=row["inquiry"]),
        }
        item["ok"] = ok
        item["exact_all"] = all(ok.values())

    n = len(results)
    acc = {f: _div(sum(1 for r in results if r["ok"][f]), n) for f in FIELDS}
    exact_all = _div(sum(1 for r in results if r["exact_all"]), n)
    macro_field_acc = _div(sum(acc[f] for f in FIELDS), len(FIELDS))

    by_difficulty = {}
    for diff in DIFFICULTIES:
        subset = [r for r in results if r["row"]["difficulty"] == diff]
        by_difficulty[diff] = {
            "n": len(subset),
            "exact_all": _div(sum(1 for r in subset if r["exact_all"]), len(subset)),
        }

    by_trap = {}
    for trap in TRAPS:
        subset = [r for r in results if r["row"].get("trap") == trap]
        target = TRAP_TARGET[trap]
        by_trap[trap] = {
            "n": len(subset),
            "exact_all": _div(sum(1 for r in subset if r["exact_all"]), len(subset)),
            "target": target,
            "target_acc": _div(sum(1 for r in subset if r["ok"][target]), len(subset)),
        }
    no_trap = [r for r in results if r["row"].get("trap") is None]
    by_trap["(없음)"] = {
        "n": len(no_trap),
        "exact_all": _div(sum(1 for r in no_trap if r["exact_all"]), len(no_trap)),
        "target": "-",
        "target_acc": 0.0,
    }

    parse_fail_by_field = {
        f: sum(1 for r in results if r["pred"][f] == PARSE_FAIL) for f in FIELDS
    }
    return {
        "n": n,
        "acc": acc,
        "exact_all": exact_all,
        "macro_field_acc": macro_field_acc,
        "by_difficulty": by_difficulty,
        "by_trap": by_trap,
        "parse_fail_by_field": parse_fail_by_field,
        "parse_fail": sum(parse_fail_by_field.values()),
        "parse_fail_rows": sum(
            1 for r in results if any(r["pred"][f] == PARSE_FAIL for f in FIELDS)
        ),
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


def _one_line(text, limit=46):
    t = re.sub(r"\s+", " ", str(text)).strip()
    return t if len(t) <= limit else t[: limit - 1] + "…"


def print_summary(metrics, results, run_id, prompt_ver, prompt_sha, elapsed, note):
    m = metrics
    print()
    print("=" * 76)
    print("run_id         : {}".format(run_id))
    print("model          : {}".format(MODEL))
    print("prompt         : {} ({})".format(prompt_ver, PROMPT_SOURCES[prompt_ver][0]))
    print("prompt_sha     : {}".format(prompt_sha))
    print("note           : {}".format(note))
    print("n / elapsed    : {} / {:.1f}s".format(m["n"], elapsed))
    print("-" * 76)
    print("exact_all      : {:.4f}".format(m["exact_all"]))
    print("macro_field_acc: {:.4f}".format(m["macro_field_acc"]))
    for f in FIELDS:
        print("acc_{:<11}: {:.4f}".format(f, m["acc"][f]))
    print(
        "parse_fail     : 필드 {}/{} ({:.1%}) · 행 {}/{}".format(
            m["parse_fail"], m["n"] * 3, _div(m["parse_fail"], m["n"] * 3),
            m["parse_fail_rows"], m["n"],
        )
    )
    print("                 " + ", ".join(
        "{}={}".format(f, m["parse_fail_by_field"][f]) for f in FIELDS
    ))

    print()
    print("[난이도별 exact_all]")
    for diff in DIFFICULTIES:
        info = m["by_difficulty"][diff]
        if info["n"]:
            print("  {:<8} n={:<4} exact_all={:.4f}".format(diff, info["n"], info["exact_all"]))
        else:
            print("  {:<8} n=0    exact_all=-".format(diff))

    print()
    print("[함정별] exact_all / 함정이 노리는 필드 정확도")
    for trap in TRAPS + ["(없음)"]:
        info = m["by_trap"][trap]
        label = _pad(trap, 12)
        if not info["n"]:
            print("  {} n=0    exact_all=-".format(label))
            continue
        if info["target"] == "-":
            print("  {} n={:<4} exact_all={:.4f}".format(label, info["n"], info["exact_all"]))
        else:
            print(
                "  {} n={:<4} exact_all={:.4f}   acc_{}={:.4f}".format(
                    label, info["n"], info["exact_all"], info["target"], info["target_acc"]
                )
            )

    wrong = [r for r in results if not r["exact_all"]]
    print()
    print("[오답 목록] 총 {}건 (최대 20건, 필드별 gold→pred)".format(len(wrong)))
    for item in wrong[:20]:
        row = item["row"]
        bad = [f for f in FIELDS if not item["ok"][f]]
        detail = " | ".join(
            "{}: {} → {}".format(
                FIELD_KO[f], _one_line(gold_display(row, f), 22), _one_line(item["pred"][f], 26)
            )
            for f in bad
        )
        print("  {} [{}/{}] {}".format(row["id"], row["difficulty"], row.get("trap"), detail))
        print("      문의: {}".format(_one_line(row["inquiry"], 60)))
    print("=" * 76)


def write_runs_csv(row):
    os.makedirs(RESULT_DIR, exist_ok=True)
    exists = os.path.exists(RUNS_CSV)
    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        if not exists:
            writer.writerow(RUNS_HEADER)
        writer.writerow(row)


def write_predictions_csv(path, results):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(PREDICTIONS_HEADER)
        for item in results:
            row, pred, ok = item["row"], item["pred"], item["ok"]
            raw = (item["raw_output"] or "").replace("\r\n", "\n").replace("\n", " / ")
            writer.writerow([
                row["id"],
                row["inquiry"],
                row["difficulty"],
                "" if row.get("trap") is None else row["trap"],
                row["gold"]["asset_id"], pred["asset_id"], int(ok["asset_id"]),
                row["gold"]["os"], pred["os"], int(ok["os"]),
                "true" if row["gold"]["symptom"] else "false", pred["symptom"], int(ok["symptom"]),
                int(item["exact_all"]),
                item["latency_ms"],
                raw,
            ])


def write_errors_csv(path, results):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(ERRORS_HEADER)
        for item in results:
            row = item["row"]
            for field in FIELDS:
                if item["ok"][field]:
                    continue
                writer.writerow([
                    row["id"],
                    "" if row.get("trap") is None else row["trap"],
                    row["difficulty"],
                    FIELD_KO[field],
                    gold_display(row, field),
                    item["pred"][field],
                    row["inquiry"],
                ])


# ------------------------------------------------------------------------ CLI


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="IT 문의 정보추출 태스크 평가 러너")
    parser.add_argument("--rescore", nargs="+", metavar="RUN_ID",
                        help="저장된 예측을 API 재호출 없이 현재 채점기로 다시 채점 (--prompt 불필요)")
    parser.add_argument("--prompt", choices=["v1", "v2"],
                        help="평가할 프롬프트 버전 (v1=llm_extract.py, v2=llm_extract_v2.py)")
    parser.add_argument("--note", help="이번 실험의 변경사항 메모 (CSV에 저장). --dry-run 제외 필수")
    parser.add_argument("--dataset", default="eval_extract.jsonl", help="평가 데이터셋 JSONL 경로")
    parser.add_argument("--sample", type=int, default=None,
                        help="trap 비율을 유지하며 N건 추출 (--limit 보다 우선)")
    parser.add_argument("--limit", type=int, default=None, help="앞에서 N건만 평가 (기본 전체)")
    parser.add_argument("--difficulty", choices=DIFFICULTIES, help="난이도 필터")
    parser.add_argument("--trap", choices=TRAPS + ["None"], help="함정 필터")
    parser.add_argument("--seed", type=int, default=0, help="--sample 추출 시드 (기본 0)")
    parser.add_argument("--concurrency", type=int, default=6, help="동시 호출 수 (기본 6)")
    parser.add_argument("--dry-run", action="store_true",
                        help="API 호출 없이 데이터셋 로드/스키마 검증만 수행")
    args = parser.parse_args(argv)
    if args.rescore:
        return args
    if not args.prompt:
        parser.error("--prompt 는 필수입니다 (--rescore 제외)")
    if not args.dry_run and not args.note:
        parser.error("--note 는 필수입니다 (--dry-run 제외)")
    if args.concurrency < 1:
        parser.error("--concurrency 는 1 이상이어야 합니다")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 는 1 이상이어야 합니다")
    if args.sample is not None and args.sample < 1:
        parser.error("--sample 은 1 이상이어야 합니다")
    return args


def _runs_row(run_id, iso_dt, dataset, prompt_ver, prompt_sha, metrics, elapsed, note):
    return [
        run_id, iso_dt, dataset, metrics["n"], MODEL, prompt_ver, prompt_sha,
        "{:.4f}".format(metrics["exact_all"]),
        "{:.4f}".format(metrics["macro_field_acc"]),
    ] + [
        "{:.4f}".format(metrics["acc"][f]) for f in FIELDS
    ] + [
        "{:.4f}".format(metrics["by_difficulty"][d]["exact_all"]) for d in DIFFICULTIES
    ] + [
        "{:.4f}".format(metrics["by_trap"][t]["exact_all"]) for t in TRAPS
    ] + [
        "{:.1f}".format(elapsed),
        metrics["parse_fail"],
        note,
    ]


def rescore(run_ids, dataset):
    """저장된 *_extract_predictions.csv 를 현재 채점기(SCORER_VER)로 다시 채점한다.

    모델 호출은 하지 않는다(증상 의미 판정용 judge 호출만, 캐시 미스분).
    새 run_id 로 extract_runs.csv 에 한 줄 추가하고 note 에 원본 run_id 와 채점기 버전을 남긴다.
    cost.csv 에는 쓰지 않는다(추출 비용은 원본 실행에 이미 기록됨).
    """
    rows_by_id = {r["id"]: r for r in load_dataset(dataset)[0]}
    with open(dataset, "rb") as fp:  # 정답 라벨이 바뀌면 점수도 바뀌므로 데이터셋 버전을 note 에 남긴다
        ds_sha = hashlib.sha256(fp.read()).hexdigest()[:8]
    src_runs = {r["run_id"]: r for r in csv.DictReader(open(RUNS_CSV, encoding="utf-8"))}
    for src in run_ids:
        if src not in src_runs:
            raise SystemExit("extract_runs.csv 에 없는 run_id: {}".format(src))
        meta = src_runs[src]
        path = os.path.join(RESULT_DIR, "{}_extract_predictions.csv".format(src))
        results = []
        for p in csv.DictReader(open(path, encoding="utf-8")):
            results.append({
                "row": rows_by_id[p["id"]],
                "pred": {"asset_id": p["pred_asset_id"], "os": p["pred_os"], "symptom": p["pred_symptom"]},
                "latency_ms": int(p["latency_ms"] or 0),
                "raw_output": p["raw_output"],
            })
        metrics = compute_metrics(results)
        now = datetime.now()
        run_id = now.strftime("%Y%m%d-%H%M%S") + "r"
        while os.path.exists(os.path.join(RESULT_DIR, "{}_extract_predictions.csv".format(run_id))):
            time.sleep(1)
            now = datetime.now()
            run_id = now.strftime("%Y%m%d-%H%M%S") + "r"
        note = "[rescore {} ds:{} of {}] {}".format(SCORER_VER, ds_sha, src, meta["note"])
        write_predictions_csv(os.path.join(RESULT_DIR, "{}_extract_predictions.csv".format(run_id)), results)
        write_errors_csv(os.path.join(RESULT_DIR, "{}_extract_errors.csv".format(run_id)), results)
        write_runs_csv(_runs_row(run_id, now.replace(microsecond=0).isoformat(), meta["dataset"],
                                 meta["prompt_ver"], meta["prompt_sha256"], metrics,
                                 float(meta["elapsed_sec"]), note))
        print("{} → {}  {}  exact_all {} → {:.4f}".format(
            src, run_id, meta["prompt_ver"], meta["exact_all"], metrics["exact_all"]))
    print("[judge] 신규 호출 {}회 · in {} / out {} 토큰 · ${:.5f}".format(
        JUDGE_USAGE["calls"], JUDGE_USAGE["input"], JUDGE_USAGE["output"], cost_of(JUDGE_USAGE)))
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.rescore:
        return rescore(args.rescore, args.dataset)
    if args.note:
        args.note = "{} [scorer {}]".format(args.note, SCORER_VER)
    global ACTIVE_PROMPT, ACTIVE_PARSER, ACTIVE_VERSION
    ACTIVE_VERSION = args.prompt
    ACTIVE_PROMPT = load_prompt(args.prompt)
    ACTIVE_PARSER = PARSERS[args.prompt]
    prompt_sha = hashlib.sha256(ACTIVE_PROMPT.encode("utf-8")).hexdigest()[:12]

    rows, warnings = load_dataset(
        args.dataset, args.difficulty, args.trap, args.limit, args.sample, args.seed
    )
    for w in warnings:
        sys.stderr.write("[경고] {}\n".format(w))

    if args.dry_run:
        print("[dry-run] dataset   : {}".format(args.dataset))
        print("[dry-run] model     : {}".format(MODEL))
        print("[dry-run] prompt    : {} ({}, {}자)".format(
            args.prompt, PROMPT_SOURCES[args.prompt][0], len(ACTIVE_PROMPT)))
        print("[dry-run] prompt_sha: {}".format(prompt_sha))
        print("[dry-run] user 형식 : {}".format(
            build_user_message("…").replace("\n", "\\n")))
        print("[dry-run] 스키마 검증 통과, 평가 대상 {}건".format(len(rows)))

        trap_counts = {}
        for r in rows:
            key = r["trap"] if r["trap"] else "(없음)"
            trap_counts[key] = trap_counts.get(key, 0) + 1
        print("[dry-run] trap 분포  : " + ", ".join(
            "{}={}".format(t, trap_counts.get(t, 0)) for t in TRAPS + ["(없음)"]))

        diff_counts = {}
        for r in rows:
            diff_counts[r["difficulty"]] = diff_counts.get(r["difficulty"], 0) + 1
        print("[dry-run] 난이도 분포: " + ", ".join(
            "{}={}".format(d, diff_counts.get(d, 0)) for d in DIFFICULTIES))

        gold_none = {
            "asset_id": sum(1 for r in rows if is_none_form(r["gold"]["asset_id"])),
            "os": sum(1 for r in rows if is_none_form(r["gold"]["os"])),
            "symptom": sum(1 for r in rows if not r["gold"]["symptom"]),
        }
        print("[dry-run] gold 없음  : " + ", ".join(
            "{}={}/{}".format(f, gold_none[f], len(rows)) for f in FIELDS))
        print("[dry-run] API 호출 없이 종료합니다.")
        return 0

    if not rows:
        raise SystemExit("평가 대상이 0건입니다. --limit/--sample/--difficulty/--trap 을 확인하세요.")

    now = datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S")
    print("평가 시작: n={} model={} prompt={} concurrency={} prompt_sha={}".format(
        len(rows), MODEL, args.prompt, args.concurrency, prompt_sha))

    started = time.time()
    results = run_predictions(rows, args.concurrency)
    elapsed = time.time() - started

    metrics = compute_metrics(results)

    os.makedirs(RESULT_DIR, exist_ok=True)
    predictions_path = os.path.join(RESULT_DIR, "{}_extract_predictions.csv".format(run_id))
    errors_path = os.path.join(RESULT_DIR, "{}_extract_errors.csv".format(run_id))
    write_predictions_csv(predictions_path, results)
    write_errors_csv(errors_path, results)

    write_runs_csv([
        run_id,
        now.replace(microsecond=0).isoformat(),
        args.dataset,
        metrics["n"],
        MODEL,
        args.prompt,
        prompt_sha,
        "{:.4f}".format(metrics["exact_all"]),
        "{:.4f}".format(metrics["macro_field_acc"]),
    ] + [
        "{:.4f}".format(metrics["acc"][f]) for f in FIELDS
    ] + [
        "{:.4f}".format(metrics["by_difficulty"][d]["exact_all"]) for d in DIFFICULTIES
    ] + [
        "{:.4f}".format(metrics["by_trap"][t]["exact_all"]) for t in TRAPS
    ] + [
        "{:.1f}".format(elapsed),
        metrics["parse_fail"],
        args.note,
    ])

    tot = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    cost = 0.0
    for r in results:
        u = r.get("usage") or {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        for k in tot:
            tot[k] += u.get(k, 0)
        cost += cost_of(u)
    lat = sorted(r["latency_ms"] for r in results if r["latency_ms"] > 0)
    nn = len(results) or 1
    pick = lambda q: lat[min(int(len(lat) * q), len(lat) - 1)] if lat else 0
    _exists = os.path.exists(COST_CSV)
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(COST_CSV, "a", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        if not _exists:
            w.writerow(COST_HEADER)
        w.writerow([
            run_id, now.replace(microsecond=0).isoformat(), "extraction", args.prompt, MODEL, len(results),
            tot["input"], tot["output"], tot["cache_read"], tot["cache_write"],
            "{:.1f}".format(tot["input"] / nn), "{:.1f}".format(tot["output"] / nn),
            pick(0.50), pick(0.95), int(sum(lat) / len(lat)) if lat else 0,
            "{:.1f}".format(elapsed), "{:.2f}".format(nn / elapsed if elapsed else 0),
            "{:.6f}".format(cost), "{:.6f}".format(cost / nn), "{:.4f}".format(cost / nn * 1000),
            args.note,
        ])
    print("\n[비용/속도] in {} · out {} 토큰 · ${:.5f} (건당 ${:.6f}, 1000건 ${:.2f})".format(
        tot["input"], tot["output"], cost, cost / nn, cost / nn * 1000))
    print("           지연 p50 {}ms · p95 {}ms · 처리율 {:.2f}건/초".format(
        pick(0.50), pick(0.95), nn / elapsed if elapsed else 0))

    print_summary(metrics, results, run_id, args.prompt, prompt_sha, elapsed, args.note)
    print()
    print("저장 완료:")
    print("  {}".format(RUNS_CSV))
    print("  {}".format(predictions_path))
    print("  {}".format(errors_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
