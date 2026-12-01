"""eval_extract_runner.py 의 파싱/채점 유닛테스트 (오프라인, API 호출 없음).

실행:
    ./venv/bin/python test_extract_parse.py

V1_REAL 케이스는 claude-haiku-5-5 + llm_extract.py SYSTEM_PROMPT 로 실제 받은 출력이다.
"""

import sys
import unittest

import eval_extract_runner as R

NONE = R.NONE
FAIL = R.PARSE_FAIL


# ---------------------------------------------------------------------------
# v1: 실제 모델 출력 (12건). expected 는 (asset_id, os, 증상판정) 이며
# 증상은 정확 문자열 대신 `없음` 여부 + 포함돼야 하는 키워드로 검사한다.
# ---------------------------------------------------------------------------
V1_REAL = [
    (
        "e001",
        "자산번호는 NB-4410이고, 운영체제는 윈도우 11입니다. 증상은 윈도우 11로 업그레이드한 뒤 부팅이 되지 않는다는 것입니다.",
        "NB-4410", "윈도우 11", ["부팅"],
    ),
    (
        "e006",
        "자산번호는 MB-5510이고, 운영체제는 맥북이라고만 되어 있어 구체적인 OS 버전은 문의에 없습니다. "
        "증상은 사내 VPN이 실행 직후 종료된다는 것입니다.",
        "MB-5510", NONE, ["vpn"],
    ),
    (
        "e014",
        "문의에서 확인되는 내용은 다음과 같습니다. 증상은 회의실 공용 태블릿의 화면이 깨져서 보인다는 것입니다. "
        "asset_id는 문의에 없습니다. OS 정보도 문의에 없습니다.",
        NONE, NONE, ["화면", "깨"],
    ),
    (
        "e019",
        "문의에서 추출한 내용을 정리하면 다음과 같습니다. 자산 ID(asset_id)는 문의에 없습니다. "
        "운영체제(os)도 문의에 없습니다. 증상은 개발 서버 10.20.3.15에 SSH 접속이 timeout 된다는 것입니다.",
        NONE, NONE, ["ssh", "timeout"],
    ),
    (
        "e022",
        "자산번호는 NB-3301입니다. 이 문의에는 운영체제(OS)에 대한 언급이 없으므로 OS 정보는 없습니다. "
        "증상은 명시되어 있지 않으며, 요청 내용은 개발 도구 설치를 위한 관리자 권한 요청입니다.",
        "NB-3301", NONE, None,
    ),
    (
        "e026",
        "문의 내용에는 신규 입사자 계정 생성을 요청하는 내용만 있습니다. 따라서 asset_id는 없고, os는 없으며, "
        "증상도 없습니다. 문의에 해당 항목에 대한 정보가 포함되어 있지 않습니다.",
        NONE, NONE, None,
    ),
    (
        "e032",
        "문의에서 추출한 내용은 다음과 같습니다. 자산 번호(asset_id)는 AST 7781이고, "
        "운영체제(os)는 문의에 명시되어 있지 않지만 기기가 맥북 프로라는 정보는 있습니다. "
        "증상은 키보드 일부 키가 눌리지 않는다는 것입니다.",
        "AST-7781", NONE, ["키보드"],
    ),
    (
        "e034",
        "문의에서 asset_id와 os는 언급되어 있지 않아 확인할 수 없습니다. 증상은 프린터가 인쇄를 하지 못한다는 것입니다.",
        NONE, NONE, ["프린터", "인쇄"],
    ),
    (
        "e047",
        "NB-4001 장비에 이상이 있다는 내용만 확인됩니다. 자산 번호는 NB-4001로 보입니다. "
        "운영체제 정보는 문의에 없습니다. 구체적인 증상도 문의에 나와 있지 않고, \"이상하다\"는 표현만 있습니다.",
        "NB-4001", NONE, None,
    ),
    (
        "e055",
        "자산 ID는 LAP-0412이고, 운영체제는 Windows 11입니다. 증상은 Teams에서 화면 공유를 할 때 "
        "화면이 검게 나타나는 것입니다.",
        "LAP-0412", "Windows 11", ["teams", "화면"],
    ),
    (
        "e057",
        "문의에서 추출한 내용을 자연어로 정리하면 다음과 같습니다. 자산 번호(asset_id)는 NB-9900이고, "
        "운영체제(os)는 윈도우 11입니다. 증상은 문의에 명시되어 있지 않고, 요청 사항은 반납 절차 안내와 "
        "퇴사 예정이라는 정보입니다.",
        "NB-9900", "윈도우 11", None,
    ),
    (
        "e060",
        "자산 번호(asset_id)는 문의에 없습니다. 운영체제(os)는 윈도우 11로 언급되어 있습니다. "
        "증상은 윈도우 11로 업그레이드한 NB-4545 노트북에서 프린터가 인식되지 않는다는 것입니다. "
        "참고로 NB-4545는 장비 모델명으로 보이며 자산 번호로 명시된 것은 아니어서, asset_id는 없다고 답드립니다.",
        NONE, "윈도우 11", ["프린터"],
    ),
]


# v1 스모크 실행(--sample 8)에서 받은 실제 출력. 여기서 파서 버그 2건을 잡아 보정했다.
#  (1) 조사 연쇄 제거 버그: "증상은 와이파이가" -> "파이가" (e030)
#  (2) 값이 라벨 앞에 오는 형태: "nb-2024 노트북이 asset_id로 보이며" (e030)
V1_REAL_SMOKE = [
    (
        "s-e006",
        "자산번호는 MB-5510입니다. 운영체제는 문의에 명시되어 있지 않으며, 맥북이라는 기기 정보만 있습니다. "
        "증상은 사내 VPN이 실행 직후 종료된다는 것입니다.",
        "MB-5510", NONE, ["vpn"],
    ),
    (
        "s-e014",
        "문의에는 asset_id 정보가 없고, os 정보도 없습니다. 증상은 회의실 공용 태블릿의 화면이 깨져서 보인다는 것입니다.",
        NONE, NONE, ["화면", "깨"],
    ),
    (
        "s-e020",
        "문의에서 추출한 내용을 말씀드리면, asset_id는 문의에 나와 있지 않습니다. os 역시 언급되어 있지 않습니다. "
        "증상은 내선 7742번 전화기에서 발신이 되지 않는다는 것입니다.",
        NONE, NONE, ["발신", "전화"],
    ),
    (
        "s-e028",
        "자산 ID는 NB-6611로 확인됩니다. 문의에는 운영체제(OS)에 대한 정보가 없어서 OS는 없다고 말씀드릴 수 있습니다. "
        "증상은 어제 설치된 보안 패치 이후 부팅 속도가 두 배 느려졌다는 것입니다.",
        "NB-6611", NONE, ["부팅", "느"],
    ),
    (
        "s-e030",
        "nb-2024 노트북이 asset_id로 보이며, 문의에서 OS 정보는 언급되지 않아 확인할 수 없습니다. "
        "증상은 와이파이가 잡히지 않는다는 것입니다.",
        "NB-2024", NONE, ["와이파이"],
    ),
    (
        "s-e034",
        "문의에서 추출한 정보는 다음과 같습니다. 자산 번호(asset_id)는 문의에 없습니다. "
        "운영체제(os)도 문의에 없습니다. 증상은 프린터가 인쇄를 하지 못한다는 것입니다.",
        NONE, NONE, ["프린터", "인쇄"],
    ),
    (
        "s-e051",
        "문의에서 자산 ID(asset_id)는 \"NB-2002\"로 확인됩니다. 운영체제(os)는 문의에 언급되어 있지 않아 알 수 없습니다. "
        "증상은 해당 장비에 설치 권한이 없어서 보안 프로그램 업데이트가 실패한다는 것입니다.",
        "NB-2002", NONE, ["업데이트", "실패"],
    ),
]


# 과제 명세가 요구한 표기 변형 + 흔히 나올 수 있는 형태
V1_SYNTHETIC = [
    ("콜론형", "asset_id: MB-5510\nos: 윈도우 11\n증상: VPN 실행 직후 종료",
     "MB-5510", "윈도우 11", ["vpn"]),
    ("자산번호는~입니다", "자산번호는 MB-5510입니다. 운영체제는 윈도우 11입니다. 증상은 부팅 실패입니다.",
     "MB-5510", "윈도우 11", ["부팅"]),
    ("괄호병기 부재", "자산번호(asset_id)는 문의에 없습니다. 운영체제는 없습니다. 증상은 프린터 인쇄 불가입니다.",
     NONE, NONE, ["프린터"]),
    ("공백자산번호", "자산번호는 AST 7781입니다. OS는 알 수 없습니다. 증상은 키보드 일부 키 미입력입니다.",
     "AST-7781", NONE, ["키보드"]),
    ("증상에 없음표현", "자산번호는 MON-2210입니다. 운영체제는 문의에 없습니다. 증상은 모니터가 신호 없음으로 표시되는 것입니다.",
     "MON-2210", NONE, ["신호", "모니터"]),
    ("증상이 ~않습니다", "자산번호는 PC-3310입니다. 운영체제 정보는 없습니다. 증상은 외장 하드가 탐색기에 나타나지 않는다는 것입니다.",
     "PC-3310", NONE, ["외장", "하드"]),
    ("전부 없음", "asset_id는 없습니다. os는 없습니다. 증상도 없습니다.", NONE, NONE, None),
    ("기기명 os 추론 거부", "자산번호는 MB-5510이고, 운영체제는 맥북이라는 기기명만 있어 알 수 없습니다. 증상은 VPN 종료입니다.",
     "MB-5510", NONE, ["vpn"]),
]


# ---------------------------------------------------------------------------
# v2: 마크다운 5섹션
# ---------------------------------------------------------------------------
def v2_doc(asset, os_, symptom, with_sections=True, extra_tail=""):
    head = ""
    if with_sections:
        head = (
            "### 1. 분류 해석\n빈값이므로 원문만 보고 판단한다.\n\n"
            "### 2. 근거 인용\n- asset_id: \"자산번호 {a}\"\n- os: 없음\n- 증상: \"인용\"\n\n"
            "### 3. 항목별 판정\n- **asset_id**: {a} — 자산번호가 명시되어 있다.\n"
            "- **os**: 없음 — 기기명만 있다.\n- **증상**: 섹션3 값 — 원문 서술이다.\n\n"
            "### 4. 추측 점검\n추측으로 채운 값이 없다.\n\n"
        ).format(a=asset)
    return (
        head
        + "### 5. 추출 결과\n"
        + "- **asset_id**: {}\n- **os**: {}\n- **증상**: {}\n".format(asset, os_, symptom)
        + extra_tail
    )


V2_CASES = [
    ("정상", v2_doc("NB-4410", "윈도우 11", "윈도우 11 업데이트 후 부팅 불가"),
     "NB-4410", "윈도우 11", ["부팅"]),
    ("없음 3종", v2_doc("없음", "없음", "없음"), NONE, NONE, None),
    ("device_os 함정", v2_doc("MB-5510", "없음", "사내 VPN 실행 직후 종료"),
     "MB-5510", NONE, ["vpn"]),
    ("공백 자산번호", v2_doc("AST 7781", "없음", "키보드 일부 키 미입력"),
     "AST-7781", NONE, ["키보드"]),
    ("볼드 없음/콜론 공백", "### 5. 추출 결과\n- asset_id : PC-2201\n- os:윈도우 10 22H2\n- 증상 : 블루스크린 반복\n",
     "PC-2201", "윈도우 10 22H2", ["블루스크린"]),
    ("섹션5 없음(폴백=섹션3)",
     "### 3. 항목별 판정\n- **asset_id**: NB-3301 — 명시됨\n- **os**: 없음 — 언급 없음\n"
     "- **증상**: 없음 — 권한 요청만 있다.\n",
     "NB-3301", NONE, None),
    ("섹션5 뒤에 군더더기", v2_doc("NB-7120", "윈도우 11 23H2", "팬 소음과 하단 발열",
                             extra_tail="\n추가 안내: 담당자에게 전달하겠습니다.\n"),
     "NB-7120", "윈도우 11 23H2", ["팬", "소음"]),
    ("섹션 번호 변형", "##### 5) 추출 결과\n- **asset_id**: 없음\n- **os**: macOS 14.5\n- **증상**: USB-C 허브 미인식\n",
     NONE, "macOS 14.5", ["허브"]),
    ("빈 출력", "", FAIL, FAIL, FAIL),
]


class ParserTestMixin(object):
    def check(self, parser, name, text, exp_asset, exp_os, exp_symptom_kws):
        pred = parser(text)

        if exp_asset in (NONE,):
            self.assertTrue(
                R.is_none_form(pred["asset_id"]),
                "{}: asset_id 가 없음이 아님 -> {!r}".format(name, pred["asset_id"]),
            )
        elif exp_asset == FAIL:
            self.assertEqual(FAIL, pred["asset_id"], name)
        else:
            self.assertTrue(
                R.score_asset(pred["asset_id"], exp_asset),
                "{}: asset_id {!r} != {!r}".format(name, pred["asset_id"], exp_asset),
            )

        if exp_os == NONE:
            self.assertTrue(
                R.is_none_form(pred["os"]),
                "{}: os 가 없음이 아님 -> {!r}".format(name, pred["os"]),
            )
        elif exp_os == FAIL:
            self.assertEqual(FAIL, pred["os"], name)
        else:
            self.assertTrue(
                R.score_os(pred["os"], exp_os, [exp_os]),
                "{}: os {!r} != {!r}".format(name, pred["os"], exp_os),
            )

        if exp_symptom_kws is None:
            self.assertTrue(
                R.is_none_form(pred["symptom"]),
                "{}: 증상이 없음이 아님 -> {!r}".format(name, pred["symptom"]),
            )
        elif exp_symptom_kws == FAIL:
            self.assertEqual(FAIL, pred["symptom"], name)
        else:
            self.assertTrue(
                R.score_symptom(pred["symptom"], True, [[kw] for kw in exp_symptom_kws]),
                "{}: 증상 {!r} 에 {} 가 없음".format(name, pred["symptom"], exp_symptom_kws),
            )


class TestV1Real(unittest.TestCase, ParserTestMixin):
    def test_real_outputs(self):
        for name, text, a, o, s in V1_REAL:
            with self.subTest(case=name):
                self.check(R.parse_v1, name, text, a, o, s)

    def test_real_smoke_outputs(self):
        for name, text, a, o, s in V1_REAL_SMOKE:
            with self.subTest(case=name):
                self.check(R.parse_v1, name, text, a, o, s)

    def test_fabricated_symptom_is_not_none(self):
        """gold.symptom=false 인데 v1 이 요청을 증상으로 바꿔 적은 실제 사례(e024)."""
        text = ("문의에서 asset_id는 찾을 수 없어 없다고 확인됩니다. os 정보도 문의에 포함되어 있지 않아 없습니다. "
                "증상은 공유 드라이브의 마케팅 폴더에 쓰기 권한이 필요하다는 내용으로, 접근 권한 요청에 해당합니다.")
        pred = R.parse_v1(text)
        self.assertTrue(R.is_none_form(pred["asset_id"]))
        self.assertTrue(R.is_none_form(pred["os"]))
        self.assertFalse(R.is_none_form(pred["symptom"]))
        self.assertFalse(R.score_symptom(pred["symptom"], False, []))  # 날조 -> 오답

    def test_particle_chain_not_overstripped(self):
        pred = R.parse_v1("증상은 와이파이가 잡히지 않습니다.")
        self.assertTrue(pred["symptom"].startswith("와이파이"), pred["symptom"])

    def test_synthetic(self):
        for name, text, a, o, s in V1_SYNTHETIC:
            with self.subTest(case=name):
                self.check(R.parse_v1, name, text, a, o, s)

    def test_no_label_is_parse_fail(self):
        pred = R.parse_v1("안녕하세요. 무엇을 도와드릴까요?")
        self.assertEqual(FAIL, pred["asset_id"])
        self.assertEqual(FAIL, pred["os"])
        self.assertEqual(FAIL, pred["symptom"])

    def test_empty(self):
        pred = R.parse_v1("")
        self.assertEqual({f: FAIL for f in R.FIELDS}, pred)


class TestV2(unittest.TestCase, ParserTestMixin):
    def test_cases(self):
        for name, text, a, o, s in V2_CASES:
            with self.subTest(case=name):
                self.check(R.parse_v2, name, text, a, o, s)

    def test_section5_wins_over_section3(self):
        pred = R.parse_v2(v2_doc("NB-4410", "윈도우 11", "최종 증상"))
        self.assertEqual("최종 증상", pred["symptom"])


class TestNormalize(unittest.TestCase):
    def test_none_synonyms(self):
        for v in ["없음", "없습니다", "해당 없음", "미상", "알 수 없음", "none", "N/A", "-", "불명", " 없음."]:
            self.assertTrue(R.is_none_form(v), v)
        for v in ["NB-4410", "윈도우 11", "신호 없음으로 표시됨", "", R.PARSE_FAIL]:
            self.assertFalse(R.is_none_form(v), v)

    def test_asset_space_to_hyphen(self):
        self.assertEqual("AST-7781", R.norm_asset("AST 7781"))
        self.assertEqual("AST-7781", R.norm_asset("ast-7781"))
        self.assertEqual("AST-7781", R.norm_asset(" AST_7781 "))
        self.assertEqual("NB-2024", R.norm_asset("nb-2024"))
        self.assertEqual("NB-4410", R.norm_asset("**NB-4410**"))

    def test_score_asset(self):
        self.assertTrue(R.score_asset("AST 7781", "AST-7781"))
        self.assertTrue(R.score_asset("없습니다", "없음"))
        self.assertFalse(R.score_asset("NB-9001", "NB-9002"))
        self.assertFalse(R.score_asset("NB-9002", "없음"))
        self.assertFalse(R.score_asset("없음", "NB-9002"))
        self.assertFalse(R.score_asset(FAIL, "없음"))

    def test_score_os(self):
        self.assertTrue(R.score_os("Windows 11", "윈도우 11", ["윈도우 11", "windows 11"]))
        self.assertTrue(R.score_os("  windows   11 ", "윈도우 11", ["윈도우 11", "windows 11"]))
        self.assertTrue(R.score_os("미상", "없음", ["없음"]))
        self.assertFalse(R.score_os("macOS", "없음", ["없음"]))
        self.assertFalse(R.score_os("윈도우 10", "윈도우 11", ["윈도우 11", "windows 11"]))
        self.assertFalse(R.score_os(FAIL, "없음", ["없음"]))

    def test_score_symptom_fabrication(self):
        # gold False: 뭐라도 적으면 날조 -> 오답
        self.assertTrue(R.score_symptom("없음", False, []))
        self.assertTrue(R.score_symptom("해당 없음", False, []))
        self.assertFalse(R.score_symptom("관리자 권한 요청", False, []))
        self.assertFalse(R.score_symptom(FAIL, False, []))

    def test_score_symptom_all_groups(self):
        groups = [["vpn"], ["끊", "종료"]]
        self.assertTrue(R.score_symptom("사내 VPN 연결 후 10초 만에 끊김", True, groups))
        self.assertFalse(R.score_symptom("사내 VPN 연결 불안정", True, groups))  # 2번째 그룹 미충족
        self.assertFalse(R.score_symptom("없음", True, groups))                  # 누락
        self.assertTrue(R.score_symptom("블루스크린", True, [["블루스크린", "bsod"]]))
        self.assertTrue(R.score_symptom("BSOD 발생", True, [["블루스크린", "bsod"]]))


class TestDatasetLoad(unittest.TestCase):
    def test_load_real_dataset(self):
        rows, warnings = R.load_dataset("eval_extract.jsonl")
        self.assertEqual(60, len(rows))
        self.assertEqual([], warnings)

    def test_stratified_keeps_trap_mix(self):
        rows, _ = R.load_dataset("eval_extract.jsonl")
        picked = R.stratified_pick(rows, 8, 0)
        self.assertEqual(8, len(picked))
        traps = {str(r.get("trap")) for r in picked}
        self.assertGreaterEqual(len(traps), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]])
