"""검색 데모 로컬 서버

실행: ./venv/bin/python server.py   → http://127.0.0.1:8001
  GET /             search_demo.html
  GET /api/search   ?q=질문&k=5   → vector_search 결과
  GET /api/chunks   DB 청크 전체
  GET /api/questions  test_questions.json
"""
import json

import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

from search import BASE, all_chunks, get_collection, get_model, vector_search

PORT = 8001
app = FastAPI(title="policy 검색 데모")


@app.on_event("startup")
def warmup():
    get_model()
    get_collection()


@app.get("/")
def index():
    return FileResponse(BASE / "search_demo.html")


@app.get("/api/search")
def search(q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=50)):
    return {"query": q, "k": k, "results": vector_search(q, k)}


@app.get("/api/chunks")
def chunks():
    return all_chunks()


@app.get("/api/questions")
def questions():
    return json.loads((BASE / "test_questions.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT)
