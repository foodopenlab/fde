"""분류 태스크 v3 — v1(llm_cls.py)의 간결함 + v2의 빈값 2조건.

v1 대비 변경점은 '빈값' 블록 하나뿐이다.
few-shot, CoT 추론 단계, 출력 형식 지정, 경합 우선순위 규칙은 넣지 않았다.
v1/v2 실험에서 v2의 우위가 전부 빈값에서 나왔고 CoT·few-shot 은 오히려
경계 사례를 틀리게 만들었기 때문에, 효과가 확인된 요소만 더한다.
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

JSON이나 표 같은 형식은 쓰지 말고, 자연어 문장으로 분류 결과와 그 이유를 간단히 설명하세요."""

INQUIRIES = [
    "사내 그룹웨어에 로그인하려고 하면 계속 500 에러가 뜨면서 들어갈 수 없습니다.",
    "신규 입사자가 들어왔는데 인사 시스템 조회 권한을 받으려면 어떻게 해야 하나요?",
    "엑셀에서 피벗 테이블로 월별 합계를 내는 방법을 알려주실 수 있나요?",
    "IT 자산 반납은 몇 층에서 진행하나요? 퇴사 예정입니다.",
    "그거 아직 안 됐나요?",
]


if __name__ == "__main__":
    client = anthropic.Anthropic()

    inquiry = random.choice(INQUIRIES)
    print(f"[문의] {inquiry}\n")

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"<문의>\n{inquiry}\n</문의>"}],
    )

    for block in response.content:
        if block.type == "text":
            print(f"[분류] {block.text}")

    print(
        f"\n[토큰] input {response.usage.input_tokens} / "
        f"output {response.usage.output_tokens}"
    )
