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

JSON이나 표 같은 형식은 쓰지 말고, 자연어 문장으로 분류 결과와 그 이유를 간단히 설명하세요."""

INQUIRIES = [
    "사내 그룹웨어에 로그인하려고 하면 계속 500 에러가 뜨면서 들어갈 수 없습니다.",
    "신규 입사자가 들어왔는데 인사 시스템 조회 권한을 받으려면 어떻게 해야 하나요?",
    "엑셀에서 피벗 테이블로 월별 합계를 내는 방법을 알려주실 수 있나요?",
    "회사 와이파이가 3층 회의실에서만 계속 끊깁니다.",
    "VPN 접속 계정이 비활성화됐다고 나오는데 재발급 가능한가요?",
    "노트북 전원 버튼을 눌러도 아무 반응이 없습니다. 어제까지는 잘 됐어요.",
    "사내 메신저에서 특정 채널만 알림을 끄는 설정이 있나요?",
    "프린터에 용지가 걸렸다는 표시가 계속 떠서 인쇄가 안 됩니다.",
    "개발 서버 SSH 접속 권한을 저희 팀 전체에 열어주실 수 있을까요?",
    "IT 자산 반납은 몇 층에서 진행하나요? 퇴사 예정입니다.",
    "구매한 디자인 툴 라이선스를 제 계정에 할당해 주세요.",
    "모니터 두 대를 확장 모드로 연결하는 방법이 궁금합니다.",
    "전사 메일이 30분 전부터 발송도 수신도 되지 않습니다.",
    "사내 교육 프로그램 신청 마감일이 언제인지 아시나요?",
]

client = anthropic.Anthropic()

inquiry = random.choice(INQUIRIES)
print(f"[문의] {inquiry}\n")

response = client.messages.create(
    model=MODEL,
    max_tokens=1024,
    system=SYSTEM_PROMPT,
    messages=[{"role": "user", "content": inquiry}],
)

for block in response.content:
    if block.type == "text":
        print(f"[분류] {block.text}")

print(
    f"\n[토큰] input {response.usage.input_tokens} / "
    f"output {response.usage.output_tokens}"
)
