"""LLM 호출: 같은 프롬프트·스키마를 두 가지 방식으로 실행한다.

- api      : Anthropic API (웹 서비스 실시간 답변). .env의 ANTHROPIC_API_KEY 사용
- headless : Claude Code 헤드리스 `claude -p` (개발·평가용, 구독 로그인으로 실행 → API 과금 없음)
             도구·MCP 끔, 세션 저장 안 함, 빈 폴더에서 실행해 프로젝트 CLAUDE.md를 읽지 않음

모델은 두 방식 모두 Haiku 5.5 (프로젝트 규칙).
환경변수 CHATBOT_LLM=headless 로 기본 방식을 바꿀 수 있다.
"""
import json
import os
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL = "claude-haiku-5-5"
BACKEND = os.environ.get("CHATBOT_LLM", "api")
HEADLESS_DIR = Path(tempfile.gettempdir()) / "fde_chatbot_headless"


@lru_cache(maxsize=1)
def _client():
    import anthropic
    return anthropic.Anthropic()


def _api(system, user, schema, effort, max_tokens):
    resp = _client().messages.create(
        model=MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"stop_reason={resp.stop_reason}")
    text = next(b.text for b in resp.content if b.type == "text")
    u = resp.usage
    return json.loads(text), {"input": u.input_tokens, "output": u.output_tokens}


def _headless(system, user, schema, effort, timeout=300):
    HEADLESS_DIR.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")}
    cmd = ["claude", "-p", "--model", MODEL, "--effort", effort,
           "--output-format", "json", "--json-schema", json.dumps(schema, ensure_ascii=False),
           "--system-prompt", system, "--tools", "", "--strict-mcp-config",
           "--no-session-persistence", "--disable-slash-commands"]
    p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout,
                       cwd=HEADLESS_DIR, env=env)
    raw = json.loads(p.stdout)
    out = raw.get("structured_output")
    if out is None and isinstance(raw.get("result"), str):
        out = json.loads(raw["result"])
    if out is None:
        raise RuntimeError(f"headless 실패: {p.stdout[-500:]} {p.stderr[-500:]}")
    u = raw.get("usage") or {}
    return out, {"input": u.get("input_tokens"), "output": u.get("output_tokens")}


def ask(system, user, schema, effort="low", max_tokens=4000, backend=None):
    """반환: (구조화 출력 dict, {input, output, seconds, backend})"""
    backend = backend or BACKEND
    t0 = time.perf_counter()
    if backend == "headless":
        out, usage = _headless(system, user, schema, effort)
    else:
        out, usage = _api(system, user, schema, effort, max_tokens)
    usage.update(seconds=round(time.perf_counter() - t0, 2), backend=backend)
    return out, usage
