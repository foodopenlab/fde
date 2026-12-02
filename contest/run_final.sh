#!/usr/bin/env bash
# 최종 제출(v19)을 처음부터 다시 만든다. contest/ 폴더에서 실행: bash run_final.sh
# - 필요: contest/policy.pdf, contest/submission_template.json (대회 사이트에서 받기), ../.env의 ANTHROPIC_API_KEY
# - LLM 응답은 캐시(llm_quote*.json, rewrites.json)에 저장되어 있으면 다시 부르지 않는다 → 같은 결과가 재현됨
#   캐시를 지우고 돌리면 LLM 응답이 실행마다 달라져 점수가 조금(±수 문항) 달라질 수 있다
# - 리랭킹(bge-reranker-v2-m3)이 세 번 돌아 전체 1~1.5시간 걸린다 (Apple Silicon MPS 기준)
set -euo pipefail
cd "$(dirname "$0")"
PY=../venv/bin/python

$PY baseline.py      # 1. PDF 파싱(pymupdf4llm) → pages.json  (+ 공식 Baseline 제출 파일)
$PY v7.py            # 2. 정제·구간별 청킹·머리말 → chunks_v7.jsonl, 질문 재작성(Haiku) → rewrites.json, 하이브리드+리랭크
$PY v11.py           # 3. 상위 10개 후보 저장 v7_contest_results.json, Haiku 근거 인용 → llm_quote.json
$PY v13.py           # 4. 인용 위치 중심 500자 창
$PY quote_check.py   # 5. Haiku 역순 인용 → llm_quote_rev.json
$PY save_top20.py    # 6. 상위 20개 후보 저장 → v7_contest_results20.json
$PY v15.py           # 7. Haiku 인용(후보 20, 정순·역순) → v17 다수결 재료
$PY v16.py           # 8. Haiku 인용(후보 7) → v17 다수결 재료
$PY v17.py           # 9. Haiku 인용 5개 다수결 → submission_v17.json (v18의 2위 대체값)
$PY v18.py           # 10. Sonnet 5.5 인용(후보 10) → submission_v18.json (v19의 2·3위 대체값)
$PY v19.py           # 11. Sonnet 5.5 인용(후보 20) + 차선 인용 → submission_v19.json
cp submission_v19.json submission_final.json
echo "최종 제출 파일: contest/submission_final.json (= submission_v19.json)"
