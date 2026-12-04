"""보험약관 챗봇 웹 서버 (FastAPI)

실행: ../venv/bin/python server.py            → http://127.0.0.1:8002
      CHATBOT_LLM=headless ../venv/bin/python server.py   (API 대신 Claude Code 구독으로 답변)

  GET  /              채팅 화면 (web/index.html)
  POST /api/chat      {session_id, message} → SSE: stage 이벤트(condense·search·answer) → result
  POST /api/reset     {session_id} → 대화 기억 지우기
  GET  /api/health    검색기 로딩 여부·LLM 방식
"""
import json
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import llm
from pipeline import MEM_TURNS, respond
from retrieval import get_retriever

PORT = 8002
WEB = Path(__file__).parent / "web"
SESSIONS: dict[str, list] = {}       # session_id → [{question, answer}] (서버 메모리, 재시작하면 사라짐)
SEARCH_LOCK = threading.Lock()       # 임베딩·리랭커 모델은 한 번에 한 요청만


@asynccontextmanager
async def lifespan(_app):
    get_retriever()                   # 모델·인덱스를 미리 올려 첫 질문이 느리지 않게
    yield


app = FastAPI(title="보험약관 챗봇", lifespan=lifespan)


class ChatIn(BaseModel):
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    message: str = Field(min_length=1, max_length=500)


class ResetIn(BaseModel):
    session_id: str


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def public(r):
    """화면에 보낼 결과 (검색 문단은 창 원문 포함)"""
    return {
        "kind": r["kind"], "status": r["status"], "answer": r["answer"],
        "standalone": r["standalone"], "rewrite": r["rewrite"], "rider": r.get("rider"),
        "citations": r["citations"], "timings": r["timings"],
        "sources": [{"n": i, "heading": h["prefix"].strip("[]"), "section": h["section"], "page": h["page"],
                     "score": h["score"], "window": h["window"]} for i, h in enumerate(r.get("sources", []), 1)],
    }


@app.post("/api/chat")
def chat(body: ChatIn):
    history = SESSIONS.setdefault(body.session_id, [])
    q: queue.Queue = queue.Queue()

    def on_stage(name, state, **extra):
        q.put(("stage", {"stage": name, "state": state, **extra}))

    def work():
        try:
            with SEARCH_LOCK:
                r = respond(body.message, list(history), on_stage=on_stage)
            history.append({"question": r["standalone"] if r["kind"] == "question" else body.message,
                            "answer": r["answer"]})
            del history[:-MEM_TURNS * 2]
            q.put(("result", public(r)))
        except Exception as e:  # noqa: BLE001  화면에 오류를 보여 주고 연결을 닫는다
            q.put(("error", {"message": f"{type(e).__name__}: {e}"}))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def gen():
        yield sse("session", {"session_id": body.session_id})
        while (item := q.get()) is not None:
            yield sse(*item)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/reset")
def reset(body: ResetIn):
    SESSIONS.pop(body.session_id, None)
    return {"ok": True}


@app.get("/api/health")
def health():
    return {"ok": True, "llm": llm.BACKEND, "model": llm.MODEL, "chunks": len(get_retriever().chunks)}


@app.get("/")
def index():
    f = WEB / "index.html"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT)
