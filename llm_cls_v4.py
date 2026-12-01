"""분류 태스크 v4 — v3 + 빈값 few-shot 예시 1개 (CoT 없음).

v2 vs v3 실험에서 빈값 recall 은 같았으나 precision 이 1.000 -> 0.818 로 떨어졌다.
억제 효과가 few-shot 예시에서 오는지 CoT 단계에서 오는지 분리하기 위해,
v3 에 예시만 하나 추가하고 CoT·출력형식 지정은 넣지 않는다.
"""

import random

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-5-5"

SYSTEM_PROMPT = """당신은 사내 IT 헬프데스크의 문의 분류 담당자입니다.
사용자의 IT 문의를 읽고 다음 4가지 중 어디에 해당하는지 판별하세요.

- 장애: 시스템/서비스/장비가 정상 동작하지 않는 경우 (접속 불가, 오류, 멈춤, 고장 등)
- 권한: 접근 권한, 계정, 승인, 라이선스 부여/회수와 관련된 경우
- 사용법: 기능을 어떻게 쓰는지, 설정 방법을 묻는 경우
- 기타: 위 세 가지에 해당하지 않는 경우

단, 아래 두 조건을 **동시에** 만족하는 경우에만 분류하지 말고 "빈값"이라고 답하세요.
- 문의 원문에서 분류 근거가 되는 표현을 그대로 인용할 수 없다.
- 사용자가 무엇을 원하는지 자체를 특정할 수 없다.

요청 내용이 분명하다면 반드시 4가지 중 하나로 분류하세요. 문의가 짧다는 이유로,
또는 IT 담당 업무인지 애매하다는 이유로 빈값을 쓰지 마세요. 후자는 "기타"입니다.

예시를 보면 두 조건의 차이가 분명합니다.

<문의>
그거 아직 안 됐나요?
</문의>
빈값입니다. "그거"가 무엇인지 원문에서 인용할 수 없고, 어떤 처리를 원하는지도
특정할 수 없습니다. 두 조건을 모두 만족합니다.

<문의>
계정 하나 만들어 주세요.
</문의>
권한입니다. 문장은 짧지만 "계정 하나 만들어 주세요"를 근거로 인용할 수 있고,
원하는 것이 계정 생성으로 특정됩니다. 짧다는 이유만으로 빈값을 쓰지 않습니다.

JSON이나 표 같은 형식은 쓰지 말고, 자연어 문장으로 분류 결과와 그 이유를 간단히 설명하세요."""

INQUIRIES = [
    "사내 그룹웨어에 로그인하려고 하면 계속 500 에러가 뜨면서 들어갈 수 없습니다.",
    "신규 입사자가 들어왔는데 인사 시스템 조회 권한을 받으려면 어떻게 해야 하나요?",
    "IT 자산 반납은 몇 층에서 진행하나요? 퇴사 예정입니다.",
    "그거 아직 안 됐나요?",
]


if __name__ == "__main__":
    client = anthropic.Anthropic()
    inquiry = random.choice(INQUIRIES)
    print(f"[문의] {inquiry}\n")
    response = client.messages.create(
        model=MODEL, max_tokens=1024, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"<문의>\n{inquiry}\n</문의>"}],
    )
    for block in response.content:
        if block.type == "text":
            print(f"[분류] {block.text}")
