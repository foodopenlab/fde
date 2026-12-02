"""대회 제출 v22 = v19와 같고 1위 창 안에서 인용문의 위치(LEAD)만 바꾼 실험

v19까지는 남는 자리의 30%를 인용문 앞에 둔다(LEAD 0.3). 대회 정답 근거가 인용문보다 앞뒤로 길게 이어지는지 보려고
LEAD만 바꿔 같은 Sonnet 인용(llm_quote_sonnet20.json 캐시, 추가 호출 없음)으로 다시 만든다.
- v22a: LEAD 0.1 (인용을 앞쪽에, 뒤 문맥을 더)   - v22b: LEAD 0.6 (인용을 뒤쪽에, 앞 문맥을 더)
실행: ../venv/bin/python v22.py   (LEAD 0.3으로 v19가 그대로 재현되는지 먼저 확인)
"""
import json
from pathlib import Path

import v13
import v15
import v19

HERE = Path(__file__).parent


def build(lead, out_name):
    v13.LEAD = lead
    v19.write = lambda path, tq, tops: v15.write(HERE / out_name, tq, tops)
    v19.main.__globals__["argparse"].ArgumentParser.parse_args = lambda self, *a, **k: type("A", (), {"one": False})()
    v19.main()


if __name__ == "__main__":
    build(0.3, "_check_v19.json")
    a = json.loads((HERE / "submission_v19.json").read_text(encoding="utf-8"))
    b = json.loads((HERE / "_check_v19.json").read_text(encoding="utf-8"))
    print("LEAD 0.3 재현 = v19:", a == b)
    build(0.1, "submission_v22a.json")
    build(0.6, "submission_v22b.json")
    (HERE / "_check_v19.json").unlink()
