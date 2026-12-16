"""Art comparisons, grouped admission units and departments a guide does not list."""
import json
from pathlib import Path

import pytest

from llm.quota_tables import PARENT_UNITS, department_quota, quota_text
from llm.reviewed_facts import ART_INDEX, art_major_answer, discovery_answer, verified_records
from question_plan import build_question_plan

ROOT = Path(__file__).resolve().parents[1]


def test_every_2027_art_record_matches_its_source():
    assert len(verified_records(ART_INDEX)) == len(json.loads(ART_INDEX.read_text(encoding="utf-8"))["facts"]) == 15


@pytest.mark.parametrize("name, round_name, majors, kind", [
    ("서울대", "수시", ["디자인과", "동양화과", "서양화과", "조소과", "공예과"], "seoul"),
    ("서울대", "정시", ["디자인과", "동양화과", "서양화과", "조소과", "공예과"], "seoul"),
    ("고려대", "수시", ["디자인조형학부"], "korea"), ("고려대", "정시", ["디자인조형학부"], "korea"),
    ("한양대", "수시", ["응용미술교육과"], "hanyang"), ("성균관대", "정시", ["미술학과", "디자인학과"], "skku")])
def test_art_quotas_equal_the_quota_table(name, round_name, majors, kind):
    document = ROOT / f"university/{kind}/2027/{'susi' if round_name == '수시' else 'jungsi'}_text.txt"
    facts = [f for _, group in department_quota(document, majors)[0] for f in group if "모두" not in f and "합계" not in f]
    recorded = [r["quota"] for r in verified_records(ART_INDEX)
                if r["university"] == name and r["round"] == round_name and not r.get("related")]
    assert sum(int(f.split()[-1].removesuffix("명")) for f in facts) == sum(recorded)


@pytest.mark.all_years
@pytest.mark.parametrize("question, included, excluded", [
    ("실기 없는 미대 전형 있어?", ["고려대 수시", "의상디자인학과(인문계) 17명", "통합디자인학과"], ["실기 있음"]),
    ("실기 없이 갈 수 있는 디자인과 알려줘", ["서울대 수시", "고려대 수시"], ["실기 있음"]),
    ("비실기 미대 알려줘", ["서울대 수시"], ["실기 있음"]),
    ("성균관대 실기 없는 미대 있어?", ["조건에 맞는 미술·디자인 전형이 없어요", "의상학과"], ["서울대"]),
    ("건국대 수시 실기 없는 미대", ["수시에서 미술·디자인 모집단위를 뽑지 않아요", "건국대 정시"], []),
    ("서강대 미대 있어?", ["미술·디자인 실기 전형이 없어요"], ["- "]),
    ("실기 70% 이상 미대", ["응용미술교육과"], ["건국대"]),
    ("2026학년도 실기 없는 미대", ["사례 일부"], ["고려대"])])
def test_art_questions(question, included, excluded):
    answer, rows = discovery_answer(build_question_plan(question))
    assert all(text in answer for text in included)
    assert not any(text in answer for text in excluded)
    assert rows or "없어요" in answer


@pytest.mark.parametrize("document", PARENT_UNITS)
def test_grouped_departments_are_printed_in_the_guide(document):
    """Scanned pages misread a letter or two, so those lists are checked on the 2026 guide."""
    if "sogang/2027" in document:
        assert PARENT_UNITS[document] is PARENT_UNITS[document.replace("2027/", "")]
        return
    text = "".join((ROOT / document).read_text(encoding="utf-8").split()).replace("‧", "·")
    for members in PARENT_UNITS[document].values():
        for name in members.split():
            assert name in text or name.replace("&", "") in text


@pytest.mark.parametrize("document, major, round_name, included, excluded", [
    ("sogang/2027/jungsi", "국어국문학과", "정시", ["인문학부 소속", "나군 수능(일반) 37명"], []),
    ("sogang/susi", "심리학과", "수시", ["사회과학부 소속", "학생부종합(일반)은"], ["일반I"]),
    ("skku/2027/susi", "심리학과", "수시", ["심리학과: 모두 12명", "사회과학계열: 모두 127명"], []),
    ("skku/2027/jungsi", "신문방송학과", "정시", ["모집단위가 없어요", "미디어커뮤니케이션학과"], ["명,"]),
    ("konkuk/2027/jungsi", "심리학과", "정시", ["‘심리학과’라는 모집단위가 없어요"], ["이월"]),
    ("seoul/2027/jungsi", "법학과", "정시", ["모집단위가 없어요"], []),
    ("yonsei/2027/susi", "통계학과", "수시", ["‘통계학과’라는 모집단위가 없어요", "응용통계학과"], ["명"]),
    ("korea/2027/jungsi", "약학과", "정시", ["모집단위가 없어요"], []),
    ("hanyang/2027/susi", "컴퓨터공학부", "수시", ["컴퓨터소프트웨어학부"], []),
    ("hanyang/2027/susi", "정책학과", "수시", ["모두 51명"], ["없어요"])])
def test_grouped_and_missing_departments(document, major, round_name, included, excluded):
    answer, pages = quota_text(ROOT / f"university/{document}_text.txt", [major], [], [], round_name)
    assert pages and all(text in answer for text in included)
    assert not any(text in answer for text in excluded)


def test_art_question_about_an_unregistered_university_names_it():
    plan = build_question_plan("홍대 미대 실기 없이 갈 수 있어?")
    assert plan.intent == "unsupported_university" and plan.constraints["unsupported_university"] == "홍대"
    assert build_question_plan("실기 없는 미대 전형 있어?").intent == "discovery"


@pytest.mark.all_years
def test_named_art_department_gets_its_own_method():
    answer, rows = art_major_answer(build_question_plan("고려대 디자인조형학부 정시 전형방법"))
    assert "수능 70% + 실기 30%" in answer and "수시" not in answer
    assert list(rows) == [("고려대", "정시")]
    assert art_major_answer(build_question_plan("고려대 정시 경영학과 전형방법")) is None


@pytest.mark.all_years
@pytest.mark.parametrize("question, expected", [
    ("서울대 정시 경영학과 전형방법", "교과평가 20%"), ("연세대 정시 의예과 전형방법", "면접 50점"),
    ("고려대 정시 경영학과 전형방법", "수능 80% + 학생부 20%"), ("한양대 정시 관현악과 전형방법", "실기 80% + 수능 20%"),
    ("서강대 정시 경제학과 전형방법", "수능 100%"), ("성균관대 정시 국어국문학과 전형방법", "수능 100%"),
    ("건국대 정시 컴퓨터공학부 전형방법", "수능 100%")])
def test_jungsi_method_for_a_department_uses_the_checked_table(question, expected):
    from llm.reviewed_topics import load_topics, render_topic, select_topic
    plan = build_question_plan(question)
    record = select_topic(load_topics(), plan, plan.universities[0], "정시", "전형방법")
    assert record and expected in render_topic(record)


def test_design_department_alone_is_a_major():
    assert build_question_plan("서울대 디자인과 전형방법").majors == ["디자인과"]


@pytest.mark.all_years
def test_design_comparison_is_answered_before_asking_for_a_track():
    import generate_answers as answers
    result = answers.answer_one("실기 안 보는 디자인과 어디야?", None, None, None, "", "")
    assert result["decision"] == "문서탐색" and "고려대 수시" in result["answer"]
