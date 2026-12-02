"""인용 단계를 Claude Code 헤드리스(`claude -p`)로 실행 — API 키 대신 Claude Code 로그인(구독)으로 처리

- 프롬프트·스키마는 v19와 같음 (최선 인용 + 다른 위치의 차선 인용)
- 도구 없음(--tools ""), MCP 끔, 세션 저장 안 함, 빈 폴더(cwd=HEADLESS_DIR)에서 실행해 프로젝트 CLAUDE.md를 읽지 않음
- 하위 프로세스 환경에서 ANTHROPIC_API_KEY·ANTHROPIC_AUTH_TOKEN을 제거 → API 과금으로 새지 않게 함
- --bare는 쓰지 않음 (키체인을 읽지 않아 구독 로그인이 안 됨)

사용: from headless_quote import ask_headless
      ask_headless(question, passages, model="claude-opus-5-5") → (dict 또는 None, 원본 JSON)
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import v19

HEADLESS_DIR = Path(tempfile.gettempdir()) / "fde_headless_empty"
HEADLESS_DIR.mkdir(exist_ok=True)


def clean_env():
    env = dict(os.environ)
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        env.pop(k, None)
    return env


def ask_headless(question, passages, model="claude-opus-5-5", effort="medium", timeout=600):
    body = "\n\n".join(f'<passage id="{k + 1}">\n{p}\n</passage>' for k, p in enumerate(passages))
    prompt = f"<question>{question}</question>\n\n{body}"
    cmd = ["claude", "-p", "--model", model, "--effort", effort,
           "--output-format", "json", "--json-schema", json.dumps(v19.SCHEMA, ensure_ascii=False),
           "--system-prompt", v19.SYSTEM, "--tools", "", "--strict-mcp-config",
           "--no-session-persistence", "--disable-slash-commands"]
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout,
                       cwd=HEADLESS_DIR, env=clean_env())
    try:
        raw = json.loads(p.stdout)
    except json.JSONDecodeError:
        return None, {"stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:], "returncode": p.returncode}
    out = raw.get("structured_output")
    if out is None and isinstance(raw.get("result"), str):
        try:
            out = json.loads(raw["result"])
        except json.JSONDecodeError:
            out = None
    return out, raw
