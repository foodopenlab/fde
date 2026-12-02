# fde

Anthropic API(Claude Haiku 5.5)로 진행한 FDE 실습 과제 모음입니다.

## 과제 구성

### 1. IT 문의 처리 (분류 · 추출 · 채점)

| 태스크 | 프롬프트 버전 | 평가셋 | 평가 러너 |
|---|---|---|---|
| 분류: 문의 유형 판별 | `llm_cls.py` ~ `llm_cls_v5.py` | `eval_cls.jsonl` | `eval_runner.py` |
| 추출: 자산번호·OS·증상 | `llm_extract.py`, `llm_extract_v2.py` | `eval_extract.jsonl` | `eval_extract_runner.py` |
| 채점: 문의 완성도 점수 | `llm_scoring.py` ~ `llm_scoring_v5.py` | `eval_scoring.jsonl` | `eval_scoring_runner.py` |

- 평가셋 생성: `build_eval_extract.py`, `build_eval_scoring.py`
- 실행 결과: `eval_results/` (실행별 predictions·confusion CSV, `runs.csv`)
- 함수 호출 데모: `llm_fc.py`, `build_fc_demo.py` → `fc_demo.html`
- 웹 서비스: `app.py` (FastAPI, 분류 → 추출 → 채점 → 응답), 화면은 `web/`, 데모 데이터는 `users_db.json`, `assets_db.json`(가상 인물·자산)

### 2. 보험 약관 RAG

| 단계 | 파일 |
|---|---|
| PDF 파싱 비교 (pymupdf4llm / Docling / MarkItDown) | `pdf_parser_compare.py`, `parse_36_45.py` |
| 청킹 비교 | `chunk_compare.py` |
| 인덱스 구축 (Chroma) | `build_chroma.py` |
| 검색 (Vector / BM25 / Hybrid RRF) | `search.py`, `hybrid_compare.py`, `rerank_compare.py` |
| 근거 기반 답변 | `answer.py`, `answer_review.py` |
| 평가 v1 | `eval_rag.py` → `eval_report.html` |
| 평가 v2 (랜덤 100쪽 · 40문항) | `eval2_*.py` → `eval2/report/` |

### 3. 보험 약관 RAG 검색 대회 (`contest/`)

질문 250개의 근거 passage Top-5를 찾는 대회. 최종 MRR@5 0.9823 (공식 Baseline 0.5321).
파이프라인과 실행 방법은 [contest/README.md](contest/README.md), 제출별 기록은 [contest/RUN_LOG.md](contest/RUN_LOG.md), 발표 초안은 [contest/PRESENTATION.md](contest/PRESENTATION.md).
최종 근거 인용 단계만 Claude Sonnet 5.5를 쓰고(사용자 허락), 나머지 LLM 호출은 Haiku 5.5.
| 검색 데모 서버 | `server.py` |

## 실행 방법

Python 3.11 기준입니다.

```bash
python3.11 -m venv venv
./venv/bin/pip install -r requirements.txt

cp .env.example .env   # .env에 ANTHROPIC_API_KEY 입력
```

```bash
# IT 문의 태스크 평가
./venv/bin/python eval_runner.py
./venv/bin/python eval_extract_runner.py
./venv/bin/python eval_scoring_runner.py

# 웹 서비스 (http://127.0.0.1:8000)
./venv/bin/python app.py

# 약관 RAG: 인덱스 구축 후 답변 · 평가
./venv/bin/python build_chroma.py
./venv/bin/python answer_review.py
./venv/bin/python eval_rag.py
```

모든 API 호출은 `claude-haiku-5-5` 모델을 사용합니다.

## 데이터 준비

과제에서 제공된 보험 약관 원본 PDF는 레포에 포함하지 않습니다.
과제 안내에 따라 받은 PDF를 `data/policy.pdf`로 저장한 뒤 실행하세요.
`eval2/subset.pdf`와 `chroma_db/`는 스크립트(`eval2_prepare.py`, `build_chroma.py`)가 다시 생성합니다.
