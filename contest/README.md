# 보험 약관 RAG 검색 대회 — 최종 시스템

질문 250개마다 약관(294쪽)에서 근거 passage Top-5(각 500자 이하)를 찾아 제출하는 대회의 검색 시스템이다.

- 최종 제출: `submission_v19.json`(레포에는 없음, 아래 참고) — **MRR@5 0.9823 · Hit@1 0.972 · Hit@5 0.996** (공식 Baseline 0.5321)
- 제출별로 무엇을 바꿨고 점수가 어떻게 변했는지: [RUN_LOG.md](RUN_LOG.md)

## 최종 파이프라인 (v19)

```
policy.pdf
 │ 1. 파싱: pymupdf4llm (OCR 끔)
 │ 2. 정제: 쪽 끝 바닥글(SHINHAN LIFE n, 관리번호, 상품명+쪽 번호)·마크다운 기호 제거
 │ 3. 구간 나누기: 목차(7~9쪽) 기준 19개 구간 (주계약, 특약 8개, 부표, 별첨, 요약서 등)
 │ 4. 청킹: 구간마다 쪽 경계 없이 500자/100자 겹침 (597개)
 │    + 검색용 머리말 "[구간 > 제n조 제목]", 표 중간 청크에는 표 첫 줄도 (제출 passage에는 넣지 않음)
 ▼
질문
 │ 5. 질문 재작성 (Haiku 5.5): 구어체 → 약관 용어 한 문장
 │ 6. 후보: e5-small 벡터 Top-60 + BM25 Top-60 → RRF
 │    특약 이름이 있는 질문은 그 특약 구간의 후보를 더함
 │ 7. 리랭크: bge-reranker-v2-m3, 점수 = 0.7·(원래 질문) + 0.3·(재작성 질문)
 │    특약 지정 질문은 그 특약 청크를 앞으로, Top-5 중복 제거 → 상위 20개
 │ 8. 근거 인용 (Sonnet 5.5): 상위 20개를 보여 주고
 │    "질문에 직접 답하는 문장"과 "다른 위치의 차선 문장"을 글자 그대로 인용하게 함 (구조화 출력)
 │ 9. passage 만들기: 인용 문장을 원문에서 찾아, 문장이 잘리지 않는 연속 500자를 새로 자름
 │    (남는 자리의 30%를 문장 앞에 → 대회 정답이 인용보다 앞에서 시작하는 경우가 많음)
 ▼
Top-5: 1위 최선 인용 창 · 2위 차선 인용 창 · 3위 v18(후보 10개 Sonnet) 1위가 다르면 그것 · 4~5위 리랭커 순서 청크
```

## 실행 방법

### 1. 환경

```bash
# 프로젝트 루트(fde/)에서
python3.11 -m venv venv
./venv/bin/pip install -r requirements.txt
cp .env.example .env    # ANTHROPIC_API_KEY 입력
```

### 2. 대회 자료

대회 사이트(rag-contest.asmr-cove.workers.dev/files/)에서 받아 `contest/`에 둔다. 레포에는 포함하지 않는다.

- `contest/policy.pdf`
- `contest/submission_template.json`

### 3. 실행

```bash
cd contest
bash run_final.sh        # → contest/submission_final.json (= submission_v19.json)
```

`run_final.sh`가 아래 11단계를 순서대로 실행한다. 최종 2·3위 passage의 대체값이 앞 버전(v18 → v17 → Haiku 인용)에서 오기 때문에 단계가 길다.

| 순서 | 스크립트 | 만드는 것 |
|---|---|---|
| 1 | `baseline.py` | `pages.json` (파싱) |
| 2 | `v7.py` | `chunks_v7.jsonl`, `rewrites.json` (Haiku 재작성) |
| 3 | `v11.py` | `v7_contest_results.json` (상위 10), `llm_quote.json` (Haiku 인용) |
| 4 | `v13.py` | 인용 중심 창 |
| 5 | `quote_check.py` | `llm_quote_rev.json` |
| 6 | `save_top20.py` | `v7_contest_results20.json` (상위 20) |
| 7~9 | `v15.py`, `v16.py`, `v17.py` | Haiku 인용 5개 다수결 → `submission_v17.json` |
| 10 | `v18.py` | `llm_quote_sonnet.json` → `submission_v18.json` |
| 11 | `v19.py` | `llm_quote_sonnet20.json` → `submission_v19.json` |

- 소요 시간: 리랭킹이 세 번 돌아 약 1~1.5시간 (Apple Silicon MPS 기준)
- API 비용(캐시 없이 처음부터): Haiku 약 $1~2, Sonnet 약 $9

### 4. 재현성

- 검색·리랭크 단계는 결정적이다. 다시 돌린 상위 10개가 250문항 모두 같았다.
- LLM 응답(Haiku·Sonnet)은 실행마다 달라질 수 있다. 그래서 모든 응답을 캐시(`rewrites.json`, `llm_quote*.json`)에 저장하고, 캐시가 있으면 다시 부르지 않는다. **캐시가 있으면 `submission_v19.json`과 같은 파일이 만들어진다**(확인함).
- 캐시를 지우고 새로 돌리면 점수가 조금 달라질 수 있다. Haiku는 실행마다 Hit@1이 ±5문항 흔들렸다.

### 레포에 포함하지 않은 파일

대회 규칙(평가셋 외부 공유 금지, 대회 데이터 재배포 금지)에 따라 아래 파일은 `.gitignore`로 제외했다. 실행하면 로컬에 다시 만들어진다.

| 파일 | 제외 이유 |
|---|---|
| `submission_*.json`, `retrieval_log*.json`, `submit_check.html` | 대회 질문 250개와 약관 본문 |
| LLM 캐시 `rewrites.json`, `llm_quote*.json` 등 | 대회 질문이 키로 들어 있음 |
| `pages.json`, `chunks*.jsonl`, `v7_*results*.json` | 약관 본문·파싱 결과 |
| `real_dev.json`, `build_real_dev.py` | 대회 질문의 근거 위치(평가용) |

따라서 레포만으로 처음부터 실행하면 LLM을 새로 호출하므로 점수가 v19와 조금(±수 문항) 다를 수 있다. 제출한 `submission_v19.json`과 캐시는 로컬에 보관한다.

## 사용한 모델·도구·설정

| 항목 | 값 |
|---|---|
| 파싱 | pymupdf4llm 2.2, `use_ocr=False` |
| 청킹 | RecursiveCharacterTextSplitter 500자 / 100자 겹침, 구분자 `["\n", " ", ""]`, 구간별 |
| 임베딩 | `intfloat/multilingual-e5-small` (`query:`/`passage:` 접두어) |
| BM25 | rank-bm25, kiwipiepy 내용어(명사·동사·어근 등) |
| 융합 | RRF k=60, 벡터·BM25 각 Top-60, 리랭크 후보 60 (+특약 구간 20) |
| 리랭커 | `BAAI/bge-reranker-v2-m3`, max_length 512 |
| 질문 재작성 | `claude-haiku-5-5`, effort low |
| 근거 인용 | `claude-sonnet-5-5`, effort medium, 구조화 출력, server-side fallbacks |
| passage | 인용 문장 포함 연속 500자, 문장 앞 30% |

## 파일 구조

| 파일 | 내용 |
|---|---|
| `baseline.py` ~ `v23.py` | 버전별 실험. 각 파일 맨 위 docstring에 바꾼 점과 실행 방법이 있다 |
| `run_final.sh` | 최종 제출 재현 |
| `RUN_LOG.md` | 제출별 변경과 점수, 해석 |
| `PRESENTATION.md` | 5분 발표 초안 |
| `proxy_eval.py`, `proxy_qgen.py` | 자체 평가 (대리 평가셋 140문항) |
| `pseudo_eval.py` | 가채점 (v19 인용 기준) |
| `headless_quote.py` | 인용 단계를 Claude Code 헤드리스(`claude -p`)로 실행 (run12 실험) |
| `rewrite.py`, `quote_check.py`, `save_top20.py` | 단계별 보조 스크립트 |

## 규칙 관련 메모

- 모든 passage는 코드가 자동으로 만든다. 질문별 정답을 코드에 넣지 않았다.
- `real_dev.json`(대회 질문 40개의 근거 위치)은 실패 분석과 평가에만 썼고, 제출이나 코드에는 넣지 않았다. 자세한 내용은 RUN_LOG의 "자체 평가 방법과 주의"를 참고.
