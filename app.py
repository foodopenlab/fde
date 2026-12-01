"""IT 요청 웹 서비스 — FastAPI + Anthropic API.

구조
  [웹] --(user_id, session_id, message)--> [FastAPI]
                                             |- STATE        : 세션 단기기억 + 확정 슬롯
                                             |- LOCAL TOOLS  : users_db.json (유저별 스코프)
                                             |- CONTEXT      : RULES(정적) + 확정상태/사실/대화(동적)
                                             +- LLM API      : 분류 -> 추출 -> 채점 -> 응답(도구호출)

컨텍스트 엔지니어링
  정적 프리픽스(RULES + 출력형식 + few-shot)에만 cache_control 을 걸고,
  유저·세션별로 달라지는 값은 전부 동적 서픽스(user 메시지)에 둔다.
  -> 프리픽스가 바이트 단위로 고정되므로 턴이 반복될수록 캐시 적중률이 올라간다.
"""

import json
import os
import time
import uuid
from typing import Optional

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from llm_cls_v2 import SYSTEM_PROMPT as CLS_PROMPT
from llm_extract_v2 import EXTRACT_SYSTEM_PROMPT as EXTRACT_PROMPT
from llm_scoring_v2 import SCORING_SYSTEM_PROMPT as SCORING_PROMPT

load_dotenv()

MODEL = "claude-haiku-5-5"
HERE = os.path.dirname(os.path.abspath(__file__))
MEM_TURNS = 3  # 단기기억: 최근 대화 쌍 개수
MAX_FACTS = 6  # 관련 조회 사실 보관 개수

with open(os.path.join(HERE, "users_db.json"), encoding="utf-8") as f:
    DB = json.load(f)

client = anthropic.Anthropic()
app = FastAPI(title="IT 요청 웹 서비스")

# 서버 보관 상태 (원본 이력은 전송하지 않고 여기에만 남긴다)
SESSIONS: dict = {}
LOGS: dict = {}


# ---------------------------------------------------------------- LOCAL TOOLS
def t_lookup_asset(user_id: str, asset_id: str) -> dict:
    """로그인한 사용자의 자산만 조회한다."""
    mine = DB["assets"].get(user_id, {})
    rec = mine.get(str(asset_id).strip().upper())
    if rec is None:
        return {
            "found": False,
            "asset_id": asset_id,
            "reason": "본인 보유 자산 목록에 없는 자산번호입니다.",
        }
    return {"found": True, **rec}


def t_list_my_assets(user_id: str) -> dict:
    mine = DB["assets"].get(user_id, {})
    return {
        "count": len(mine),
        "assets": [
            {"asset_id": a["asset_id"], "model": a["model"], "os": a["os"], "status": a["status"]}
            for a in mine.values()
        ],
    }


def t_lookup_known_issues(os_: Optional[str] = None, model: Optional[str] = None) -> dict:
    hits = [
        i
        for i in DB["known_issues"]
        if (os_ and os_ in i["affects"]["os"]) or (model and model in i["affects"]["model"])
    ]
    return {"count": len(hits), "issues": hits}


# 도구 정의는 렌더 순서상 system 보다 앞에 온다. 바이트 단위로 고정해야
# 프리픽스 캐시가 깨지지 않으므로 모듈 상수로 둔다.
TOOLS = [
    {
        "name": "list_my_assets",
        "description": (
            "로그인한 사용자가 보유한 자산 목록을 조회한다. 자산번호를 모르거나 "
            "'내 노트북' 처럼 장비를 특정하지 못할 때 사용한다."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "lookup_asset",
        "description": (
            "자산번호로 장비 정보를 조회한다. 모델명, OS, 보유자, 부서, 상태, "
            "보증 만료일, 최근 점검일, 수리 이력을 반환한다. 로그인한 사용자의 "
            "자산이 아니면 found=false 를 반환한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "asset_id": {"type": "string", "description": "자산번호 (예: NB-20231045)"}
            },
            "required": ["asset_id"],
        },
    },
    {
        "name": "lookup_known_issues",
        "description": (
            "알려진 장애 목록에서 OS 또는 모델명에 해당하는 건을 조회한다. "
            "lookup_asset 이 반환한 os / model 값을 그대로 넣어 호출한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "os": {"type": "string", "description": "운영체제 (예: Windows 11 23H2)"},
                "model": {"type": "string", "description": "모델명 (예: ThinkPad T14 Gen4)"},
            },
            "required": [],
        },
    },
]


# ---------------------------------------------------------------- RULES (정적)
# 아래 문자열은 턴/유저와 무관하게 고정된다. 여기에만 cache_control 을 건다.
CHAT_ADDENDUM = """

## 멀티턴 입력 규약 (모든 턴 공통)
입력에는 아래 블록이 순서대로 올 수 있습니다.
- <확정 상태>: 이전 턴까지 확정된 값. 이미 확인된 사실로 취급합니다.
- <조회 사실>: 도구로 조회해 둔 사실. 추측이 아니라 확인된 값입니다.
- <최근 대화>: 직전 몇 턴의 요약. 맥락 파악에만 씁니다.
- <문의>: **이번 턴의 처리 대상**입니다.

<문의>가 이전 턴 내용을 생략한 짧은 보충 발화일 수 있습니다. 그런 경우
<확정 상태>와 <최근 대화>를 합쳐 하나의 요청으로 보고 처리하세요.
<확정 상태>에 이미 있는 값을 '없음'으로 되돌리지 마세요."""

ANSWER_PROMPT = """당신은 사내 IT 헬프데스크의 1차 응대 담당자입니다.
로그인한 사용자와 대화하며, 필요한 자산 정보는 도구로 직접 조회해 안내합니다.

## 도구 사용 규칙 (반드시 준수)
1. 자산번호를 알고 있으면 **lookup_asset 을 먼저 호출**합니다.
2. lookup_asset 이 found=true 면, 반환된 `os` 와 `model` 을 그대로 넣어
   **lookup_known_issues 를 호출**합니다. 추측값이 아니라 DB 반환값을 씁니다.
3. 자산번호를 모르면 **list_my_assets 로 보유 장비를 확인**한 뒤,
   증상과 맞는 장비가 하나로 좁혀지면 그 자산번호로 1번을 진행합니다.
   여러 대가 후보면 사용자에게 어느 장비인지 되묻습니다.
4. found=false 면 추측하지 말고, 본인 자산이 맞는지 확인을 요청합니다.
5. 도구가 반환하지 않은 값(보유자, 보증일, 장애 ID 등)을 지어내지 않습니다.
6. 장애 문의가 아니면(권한 요청·사용법 질문 등) 장애 조회를 하지 않습니다.

## 응답 규칙
- 사용자에게 보내는 **대화체 답변**을 작성합니다. 보고서가 아닙니다.
- 조회로 확인한 사실과 추정을 명확히 구분합니다.
- 알려진 장애가 증상과 맞으면 workaround 를 1차 조치로 안내합니다.
  OS·모델이 같아도 증상이 다르면 관련 없다고 말합니다.
- 정보가 부족하면 **되묻는 항목을 최대 2개로 좁혀** 구체적으로 질문합니다.
- 길이는 5문장 이내로 유지합니다. 마크다운 제목(#)은 쓰지 않습니다."""


def cached_system(text: str) -> list:
    """정적 프리픽스 1블록 + 캐시 지시."""
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


STATIC = {
    "cls": CLS_PROMPT + CHAT_ADDENDUM,
    "extract": EXTRACT_PROMPT + CHAT_ADDENDUM,
    "scoring": SCORING_PROMPT + CHAT_ADDENDUM,
    "answer": ANSWER_PROMPT + CHAT_ADDENDUM,
}


# ---------------------------------------------------------------- STATE
def get_session(session_id: str, user_id: str) -> dict:
    s = SESSIONS.get(session_id)
    if s is None:
        s = {"user_id": user_id, "turns": [], "slots": {}, "facts": []}
        SESSIONS[session_id] = s
    if s["user_id"] != user_id:
        raise HTTPException(status_code=403, detail="세션과 사용자가 일치하지 않습니다.")
    return s


def slots_block(slots: dict) -> str:
    if not slots:
        return "<확정 상태>\n아직 확정된 값이 없습니다.\n</확정 상태>"
    lines = [f"- {k}: {v}" for k, v in slots.items()]
    return "<확정 상태>\n" + "\n".join(lines) + "\n</확정 상태>"


def facts_block(facts: list) -> str:
    if not facts:
        return "<조회 사실>\n없음\n</조회 사실>"
    return "<조회 사실>\n" + "\n".join(f"- {f}" for f in facts) + "\n</조회 사실>"


def memory_block(turns: list) -> str:
    """단기기억: 최근 N쌍만, 어시스턴트 발화는 잘라서 보낸다."""
    recent = turns[-MEM_TURNS * 2 :]
    if not recent:
        return "<최근 대화>\n없음\n</최근 대화>"
    lines = []
    for t in recent:
        who = "사용자" if t["role"] == "user" else "상담원"
        body = t["content"].replace("\n", " ").strip()
        if t["role"] == "assistant" and len(body) > 220:
            body = body[:220] + "…"
        lines.append(f"- {who}: {body}")
    return "<최근 대화>\n" + "\n".join(lines) + "\n</최근 대화>"


def build_suffix(sess: dict, message: str) -> str:
    """동적 서픽스 — 매 턴 달라지는 부분. 캐시 대상이 아니다."""
    return "\n".join(
        [
            slots_block(sess["slots"]),
            facts_block(sess["facts"]),
            memory_block(sess["turns"]),
            f"<문의>\n{message}\n</문의>",
        ]
    )


# ---------------------------------------------------------------- LLM 호출
def usage_of(resp) -> dict:
    u = resp.usage
    return {
        "input": u.input_tokens,
        "output": u.output_tokens,
        "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
        "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
    }


def add_usage(acc: dict, one: dict) -> None:
    for k, v in one.items():
        acc[k] = acc.get(k, 0) + v


def call_stage(stage: str, suffix: str) -> tuple:
    resp = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=cached_system(STATIC[stage]),
        messages=[{"role": "user", "content": suffix}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return text, usage_of(resp)


def call_answer(suffix: str, user_id: str, on_tool) -> tuple:
    """function calling 루프. 도구 실행은 user_id 로 스코프된다."""
    messages = [{"role": "user", "content": suffix}]
    acc = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
    calls = []

    for _ in range(6):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=1536,
            system=cached_system(STATIC["answer"]),
            tools=TOOLS,
            messages=messages,
        )
        add_usage(acc, usage_of(resp))

        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            return text, calls, acc

        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            args = dict(block.input)
            try:
                if block.name == "lookup_asset":
                    out = t_lookup_asset(user_id, args.get("asset_id", ""))
                elif block.name == "list_my_assets":
                    out = t_list_my_assets(user_id)
                elif block.name == "lookup_known_issues":
                    out = t_lookup_known_issues(args.get("os"), args.get("model"))
                else:
                    out = {"error": f"알 수 없는 도구: {block.name}"}
                is_error = "error" in out
            except Exception as exc:
                out, is_error = {"error": str(exc)}, True
            rec = {"name": block.name, "input": args, "output": out}
            calls.append(rec)
            on_tool(rec)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(out, ensure_ascii=False),
                    "is_error": is_error,
                }
            )
        messages.append({"role": "user", "content": results})

    return "(도구 호출 한도를 초과했습니다.)", calls, acc


# ---------------------------------------------------------------- 파서
def tail(text: str, marker: str) -> str:
    i = text.rfind(marker)
    return "" if i == -1 else text[i + len(marker) :].strip()


def between(text: str, marker: str) -> str:
    i = text.find(marker)
    if i == -1:
        return ""
    rest = text[i + len(marker) :]
    j = rest.find("###")
    return (rest if j == -1 else rest[:j]).strip()


def field(block: str, key: str) -> str:
    for line in block.splitlines():
        if f"**{key}**:" in line:
            return line.split(f"**{key}**:", 1)[1].strip()
    return ""


# ---------------------------------------------------------------- API
class LoginIn(BaseModel):
    user_id: str


class ChatIn(BaseModel):
    user_id: str
    session_id: str
    message: str


@app.post("/api/login")
def login(body: LoginIn):
    uid = body.user_id.strip()
    user = DB["users"].get(uid)
    if not user:
        raise HTTPException(status_code=404, detail="등록되지 않은 사번입니다.")
    return {**user, "asset_count": len(DB["assets"].get(uid, {}))}


@app.get("/api/me/{user_id}")
def me(user_id: str):
    user = DB["users"].get(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="등록되지 않은 사번입니다.")
    return {**user, "assets": t_list_my_assets(user_id)["assets"]}


@app.get("/api/logs/{request_id}")
def get_log(request_id: str):
    log = LOGS.get(request_id)
    if not log:
        raise HTTPException(status_code=404, detail="해당 request_id 로그가 없습니다.")
    return log


@app.get("/api/session/{session_id}")
def get_session_state(session_id: str):
    s = SESSIONS.get(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="세션이 없습니다.")
    return {
        "user_id": s["user_id"],
        "slots": s["slots"],
        "facts": s["facts"],
        "turn_count": len(s["turns"]),
        "memory_window": MEM_TURNS * 2,
        "turns": s["turns"],
    }


def sse(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


@app.post("/api/chat")
def chat(body: ChatIn):
    if body.user_id not in DB["users"]:
        raise HTTPException(status_code=404, detail="등록되지 않은 사번입니다.")
    sess = get_session(body.session_id, body.user_id)
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="빈 메시지입니다.")

    request_id = "req_" + uuid.uuid4().hex[:12]

    def gen():
        t_all = time.time()
        usage_total = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
        log = {
            "request_id": request_id,
            "user_id": body.user_id,
            "session_id": body.session_id,
            "message": message,
            "stages": [],
            "tool_calls": [],
        }
        LOGS[request_id] = log

        suffix = build_suffix(sess, message)
        log["context"] = {
            "static_chars": {k: len(v) for k, v in STATIC.items()},
            "dynamic_suffix": suffix,
            "dynamic_chars": len(suffix),
        }
        yield sse(
            {
                "type": "request",
                "request_id": request_id,
                "suffix": suffix,
                "static_chars": log["context"]["static_chars"],
            }
        )

        try:
            # 1 분류
            yield sse({"type": "stage_start", "stage": "cls", "label": "문의 분류"})
            t0 = time.time()
            cls_text, u = call_stage("cls", suffix)
            add_usage(usage_total, u)
            category = tail(cls_text, "### 5. 분류") or "빈값"
            ms = int((time.time() - t0) * 1000)
            log["stages"].append({"stage": "cls", "ms": ms, "usage": u, "output": cls_text})
            yield sse(
                {"type": "stage_done", "stage": "cls", "ms": ms, "usage": u,
                 "summary": category, "output": cls_text}
            )

            # 2 추출
            yield sse({"type": "stage_start", "stage": "extract", "label": "정보 추출"})
            t0 = time.time()
            ext_suffix = f"<분류>{category}</분류>\n" + suffix
            ext_text, u = call_stage("extract", ext_suffix)
            add_usage(usage_total, u)
            block = tail(ext_text, "### 5. 추출 결과")
            got = {
                "asset_id": field(block, "asset_id"),
                "os": field(block, "os"),
                "증상": field(block, "증상"),
            }
            for k, v in got.items():
                if v and v != "없음":
                    sess["slots"][k] = v
            ms = int((time.time() - t0) * 1000)
            log["stages"].append({"stage": "extract", "ms": ms, "usage": u, "output": ext_text})
            yield sse(
                {"type": "stage_done", "stage": "extract", "ms": ms, "usage": u,
                 "summary": " · ".join(f"{k}={v or '?'}" for k, v in got.items()),
                 "slots": sess["slots"], "output": ext_text}
            )

            # 3 채점
            yield sse({"type": "stage_start", "stage": "scoring", "label": "문의 품질 채점"})
            t0 = time.time()
            sc_suffix = f"<분류>{category}</분류>\n<추출>\n{block}\n</추출>\n" + suffix
            sc_text, u = call_stage("scoring", sc_suffix)
            add_usage(usage_total, u)
            # 점수표 섹션 표기가 흔들려도 합계 행을 놓치지 않도록 전문에서 찾는다.
            total = ""
            for line in sc_text.splitlines():
                stripped = line.strip()
                if "합계" in stripped and stripped.startswith("|"):
                    cells = [c for c in stripped.split("|") if c.strip()]
                    if len(cells) >= 2:
                        digits = "".join(c for c in cells[-1] if c.isdigit())
                        if digits:
                            total = digits
            gaps = between(sc_text, "### 4. 보완 요청 항목")
            ms = int((time.time() - t0) * 1000)
            log["stages"].append({"stage": "scoring", "ms": ms, "usage": u, "output": sc_text})
            yield sse(
                {"type": "stage_done", "stage": "scoring", "ms": ms, "usage": u,
                 "summary": f"합계 {total or '?'}/10", "output": sc_text}
            )

            # 4 응답 + 도구 호출
            yield sse({"type": "stage_start", "stage": "answer", "label": "자산 조회 + 응답"})
            t0 = time.time()
            emitted = []

            def on_tool(rec):
                emitted.append(rec)

            ans_suffix = (
                f"<분류>{category}</분류>\n"
                f"<추출>\n{block}\n</추출>\n"
                f"<채점>\n보완 요청 항목:\n{gaps or '없음'}\n</채점>\n" + suffix
            )
            answer, calls, u = call_answer(ans_suffix, body.user_id, on_tool)
            add_usage(usage_total, u)
            ms = int((time.time() - t0) * 1000)
            log["tool_calls"] = calls
            log["stages"].append({"stage": "answer", "ms": ms, "usage": u, "output": answer})

            for rec in calls:
                yield sse({"type": "tool", "name": rec["name"], "input": rec["input"],
                           "output": rec["output"]})

            # 조회 사실 누적 (원본이 아니라 압축된 사실만 다음 턴에 전송)
            for rec in calls:
                o = rec["output"]
                if rec["name"] == "lookup_asset" and o.get("found"):
                    fact = f"{o['asset_id']} = {o['model']} / {o['os']} / {o['status']}"
                elif rec["name"] == "lookup_asset":
                    fact = f"{rec['input'].get('asset_id')} = 본인 자산 아님"
                elif rec["name"] == "list_my_assets":
                    fact = "보유 자산 " + ", ".join(a["asset_id"] for a in o["assets"])
                else:
                    ids = [i["id"] for i in o.get("issues", [])]
                    fact = "알려진 장애 " + (", ".join(ids) if ids else "해당 없음")
                if fact not in sess["facts"]:
                    sess["facts"].append(fact)
            sess["facts"] = sess["facts"][-MAX_FACTS:]

            yield sse({"type": "stage_done", "stage": "answer", "ms": ms, "usage": u,
                       "summary": f"도구 {len(calls)}회", "output": answer})

            sess["turns"].append({"role": "user", "content": message})
            sess["turns"].append({"role": "assistant", "content": answer})

            log["usage_total"] = usage_total
            log["total_ms"] = int((time.time() - t_all) * 1000)
            log["slots"] = dict(sess["slots"])
            log["facts"] = list(sess["facts"])

            yield sse(
                {"type": "done", "request_id": request_id, "answer": answer,
                 "usage_total": usage_total, "total_ms": log["total_ms"],
                 "slots": sess["slots"], "facts": sess["facts"],
                 "turn_count": len(sess["turns"])}
            )
        except Exception as exc:  # 모델/네트워크 오류를 웹으로 전달
            log["error"] = str(exc)
            yield sse({"type": "error", "request_id": request_id, "message": str(exc)})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------- 페이지
def page(name: str) -> str:
    with open(os.path.join(HERE, "web", name), encoding="utf-8") as f:
        return f.read()


@app.get("/", response_class=HTMLResponse)
def login_page():
    return page("login.html")


@app.get("/chat", response_class=HTMLResponse)
def chat_page():
    return page("chat.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
