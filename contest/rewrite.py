"""질문을 약관 용어로 바꾸기 (Haiku 5.5) → rewrites.json 캐시

질문마다 세 가지를 만든다.
- rewrite : 약관에서 쓰는 용어로 다시 쓴 질문 한 문장 (특약 이름이 있으면 그대로 유지)
- keywords: 약관 본문에 나올 법한 핵심 용어 3~6개
- hypo    : 이 질문의 답이 될 약관 문장을 상상해서 쓴 한 문장 (가상 문서 검색용, 사실 여부는 따지지 않음)

사용: from rewrite import get_rewrites; rw = get_rewrites(questions)  → {question: {...}}
      없는 질문만 API를 부르고 rewrites.json에 저장한다.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

MODEL = "claude-haiku-5-5"
CACHE = Path(__file__).parent / "rewrites.json"

SYSTEM = """당신은 한국 치아보험 약관(신한 ThePride신한우리아이치아보험PlusⅢ, 주계약과 여러 특약) 검색을 돕습니다.
가입자가 구어체로 한 질문을, 약관 본문에서 근거 조항을 찾기 좋도록 바꿉니다.

- rewrite: 약관에서 쓰는 용어로 바꾼 질문 한 문장. 예: "병원 다닌 걸 안 알렸어요" → "계약 전 알릴 의무 위반", "돈 돌려받기" → "해약환급금".
  질문에 특약 이름이 있으면 글자 그대로 유지한다. 질문에 없는 조건을 지어내지 않는다.
- keywords: 근거 조항에 나올 법한 약관 용어 3~6개.
- hypo: 이 질문의 답이 들어 있을 약관 문장을 약관 문체로 한 문장 써 본다 (검색용 가상 문장)."""

SCHEMA = {
    "type": "object",
    "properties": {
        "rewrite": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "hypo": {"type": "string"},
    },
    "required": ["rewrite", "keywords", "hypo"],
    "additionalProperties": False,
}

client = anthropic.Anthropic()


def _one(q):
    for _ in range(3):
        resp = client.messages.create(
            model=MODEL, max_tokens=4000, system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": q}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
    return {"rewrite": q, "keywords": [], "hypo": ""}     # 실패하면 원래 질문으로 대신


def get_rewrites(questions):
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    todo = [q for q in dict.fromkeys(questions) if q not in cache]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for q, r in zip(todo, ex.map(_one, todo)):
                cache[q] = r
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"재작성 {len(todo)}개 새로 만듦 (캐시 {len(cache)}개)")
    return {q: cache[q] for q in questions}
