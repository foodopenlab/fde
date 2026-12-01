"""fc_demo.html 빌드 스크립트.

Python 파일에서 시스템 프롬프트와 더미 DB를 직접 읽어 템플릿에 주입한다.
프롬프트를 손으로 복사하지 않으므로 .py와 아티팩트가 어긋나지 않는다.
"""

import ast
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def const(filename, name):
    """실행 없이 모듈 상수를 읽는다 (import 시 API 호출을 피하기 위함)."""
    with open(os.path.join(HERE, filename), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise KeyError(f"{filename}에서 {name}을 찾을 수 없습니다")


GROUPS = [
    {"key": "match", "label": "DB 등록 자산 · 알려진 장애와 증상 일치"},
    {"key": "mismatch", "label": "DB 등록 자산 · 증상 불일치"},
    {"key": "nonfault", "label": "장애가 아닌 문의"},
    {"key": "missing", "label": "DB 미등록 / 자산번호 없음"},
]

# llm_fc.INQUIRIES 의 순서와 동일하게 분기 라벨을 매핑한다.
GROUP_OF = [
    "match", "match", "match", "match", "match",
    "mismatch", "mismatch",
    "nonfault", "nonfault",
    "missing", "missing", "missing",
]

payload = {
    "model": const("llm_fc.py", "MODEL"),
    "prompts": {
        "cls": const("llm_cls_v2.py", "SYSTEM_PROMPT"),
        "extract": const("llm_extract_v2.py", "EXTRACT_SYSTEM_PROMPT"),
        "scoring": const("llm_scoring_v2.py", "SCORING_SYSTEM_PROMPT"),
        "respond": const("llm_fc.py", "RESPOND_SYSTEM_PROMPT"),
    },
    "groups": GROUPS,
    "inquiries": [
        {"q": q, "group": g}
        for q, g in zip(const("llm_fc.py", "INQUIRIES"), GROUP_OF)
    ],
}

with open(os.path.join(HERE, "assets_db.json"), encoding="utf-8") as f:
    payload["db"] = json.load(f)

with open(os.path.join(HERE, "fc_demo.template.html"), encoding="utf-8") as f:
    template = f.read()

blob = json.dumps(payload, ensure_ascii=False)
# </script> 가 JSON 안에 있으면 스크립트 블록이 조기 종료되므로 이스케이프한다.
blob = blob.replace("</", "<\\/")

if "__PAYLOAD__" not in template:
    raise SystemExit("템플릿에 __PAYLOAD__ 자리표시자가 없습니다")

out_path = os.path.join(HERE, "fc_demo.html")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(template.replace("__PAYLOAD__", blob))

n_inq = len(payload["inquiries"])
n_assets = len(payload["db"]["assets"])
n_ki = len(payload["db"]["known_issues"])
print(f"fc_demo.html 생성 · 프롬프트 4종 · 문의 {n_inq}개 · 자산 {n_assets}건 · 장애 {n_ki}건")
for k, v in payload["prompts"].items():
    print(f"  prompts.{k}: {len(v):>5} chars")
