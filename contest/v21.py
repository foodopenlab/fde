"""대회 제출 v21 = v19 + v20 1위를 2위에 (추가 호출 없음)

v20(Opus 인용)은 Sonnet(v19)과 240/250문항에서 같은 문장을 인용했지만, 같은 답이 여러 곳에 있을 때
(요약서 ↔ 본문, 장해분류표 ↔ 특약 세부규정) 다른 사본을 골라 Hit@1이 5문항 낮았다(0.9733 < 0.9823).
어느 사본이 대회 정답인지는 문항마다 다르므로 두 선택을 모두 위에 둔다.
- 1위: v19 1위 (실제 점수가 더 좋은 쪽)
- 2위: v20 1위가 v19 1위와 다른 곳(겹침 0.5 미만)이면 그것, 아니면 v19 2위
- 3~5위: v19 2위부터 순서대로 (앞 passage와 거의 같은 것은 뺌), 모자라면 v20 순서로 채움

출력: submission_v21.json
실행: ../venv/bin/python v21.py
"""
import json
from pathlib import Path

import quote_check
from baseline import TEMPLATE
from v15 import near_dup, write

HERE = Path(__file__).parent


def main():
    tq = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    v19 = {r["id"]: r["contexts"] for r in json.loads((HERE / "submission_v19.json").read_text(encoding="utf-8"))["results"]}
    v20 = {r["id"]: r["contexts"] for r in json.loads((HERE / "submission_v20.json").read_text(encoding="utf-8"))["results"]}
    tops, n_v20 = [], 0
    for t in tq:
        a, b = v19[t["id"]], v20[t["id"]]
        out = [a[0]]
        if quote_check.overlap(b[0], a[0]) < quote_check.SAME:
            out.append(b[0])
            n_v20 += 1
        for c in a[1:] + b[1:]:
            if len(out) == 5:
                break
            if not near_dup(c, out):
                out.append(c)
        tops.append([(c, "") for c in out])
    write(HERE / "submission_v21.json", tq, tops)
    print(f"2위에 v20 1위를 넣은 문항 {n_v20}/{len(tq)}, 1위는 250문항 모두 v19와 같음")


if __name__ == "__main__":
    main()
