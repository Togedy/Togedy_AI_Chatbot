"""2027 regular-round CSAT weights, groups and eligibility, checked against the guides by hand."""
import pytest

import generate_answers as answers
from llm.reviewed_topics import load_topics, scope_major, scope_sections, scope_tracks, select_topic
from question_plan import build_question_plan, local_response

pytestmark = pytest.mark.all_years
UNIVERSITIES = ("서울대", "연세대", "고려대", "서강대", "성균관대", "한양대", "건국대")


def ask(question):
    return answers.answer_one(question, None, None, None, "", "")["answer"]


def table(question, topic):
    plan = build_question_plan(question)
    record = select_topic(load_topics(), plan, plan.universities[0], plan.rounds[0], topic)
    return scope_tracks(record, plan.tracks) if record else None


@pytest.mark.parametrize("question,topics", [
    ("고려대 정시 수능 반영비율", ["수능반영"]),
    ("한양대 정시 수학 반영비율 높아?", ["수능반영"]),
    ("연세대 정시 과탐 가산점 있어?", ["수능반영"]),
    ("한양대 정시 한국사 반영", ["수능반영"]),
    ("서울대 정시 영어 몇 등급이면 감점 얼마야?", ["영어등급"]),
    ("서강대 정시 몇 군이야?", ["모집인원"]),
    ("건국대 정시 가군 나군 다군 뭐 있어?", ["모집인원"]),
    ("건국대 정시 수능 100%야?", ["전형방법"]),
    ("서울대 정시 교과평가가 뭐야?", ["전형방법"]),
    ("서울대 정시 지역균형 뭐야?", ["전형방법"]),
    ("고려대 정시 전형요소 반영비율", ["전형방법", "수능반영"]),
    # Department names, the CSAT's name and activities are not section questions.
    ("서강대 수학과 모집인원", ["모집인원"]),
    ("고려대 국어국문학과 정시 몇명", ["모집인원"]),
    ("배터리 탐구를 했어요.", []),
])
def test_regular_round_topics(question, topics):
    assert build_question_plan(question).topics == topics


@pytest.mark.parametrize("university", UNIVERSITIES)
def test_every_university_has_csat_and_english_tables(university):
    assert table(f"{university} 정시 수능 반영비율", "수능반영")
    assert table(f"{university} 정시 영어 반영 방법", "영어등급")


def test_section_question_keeps_only_that_section():
    record = scope_sections(table("한양대 정시 한국사 반영", "수능반영"), "한양대 정시 한국사 반영")
    assert [label for label, _ in record["rows"]] == ["한국사 감점"]
    record = scope_sections(table("연세대 정시 과탐 가산점 있어?", "수능반영"), "연세대 정시 과탐 가산점 있어?")
    assert any(label == "가산점" for label, _ in record["rows"])
    assert not any(label.startswith(("영어", "한국사")) for label, _ in record["rows"])


def test_verified_weights():
    rows = dict(table("고려대 정시 수능 반영비율", "수능반영")["rows"])
    assert "9등급 24" in rows["영어 감점"] and "3%" in rows["가산점"]
    rows = dict(table("한양대 정시 수능 반영비율", "수능반영")["rows"])
    assert rows["자연계열"].startswith("국어 25%, 수학 40%")
    rows = dict(table("서강대 정시 수능 반영비율", "수능반영")["rows"])
    assert "1.1(36.7%)" in rows["A형"] and "1.3(43.3%)" in rows["B형"]


def test_named_department_drops_other_colleges():
    record = table("연세대 정시 경영학과 전형방법", "전형방법")
    labels = [label for label, _ in scope_major(record, ["경영학과"])["rows"]]
    assert labels == ["일반계열(의예과 제외)"]
    labels = [label for label, _ in scope_major(record, ["의예과"])["rows"]]
    assert labels == ["의예과"]
    record = table("성균관대 정시 경영학과 수능 반영비율", "수능반영")
    labels = [label for label, _ in scope_major(record, ["경영학과"])["rows"]]
    assert labels[0].startswith("나군 경영학과") and "한국사 감점" in labels and len(labels) == 3


def test_group_tables_answer_group_questions():
    assert "다군 318명" in ask("건국대 정시 가군 나군 다군 뭐 있어?")
    plan = build_question_plan("정시에서 가나다군 하나씩 쓸 수 있어?")
    assert plan.intent == "group_rule" and "최대 3곳" in local_response(plan)[0]


def test_seoul_regional_track_and_sogang_ged():
    record = table("서울대 정시 지역균형 뭐야?", "전형방법")
    assert [label for label, _ in record["rows"]] == ["지역균형전형"]
    text = ask("서강대 정시 검정고시도 지원 가능해?")
    assert "검정고시 합격자도 지원할 수 있어요" in text and "GPT 참고" not in text


@pytest.mark.parametrize("university,period", [
    ("서울대", "1.6.(수) 18:00"), ("연세대", "1.6.(수) 17:00"), ("고려대", "1.6.(수) 18:00"), ("서강대", "1.7.(목) 18:00"),
    ("성균관대", "1.7.(목) 18:00"), ("한양대", "1.7.(목) 18:00"), ("건국대", "1.7.(목) 17:00"),
])
def test_regular_round_application_dates(university, period):
    text = ask(f"{university} 정시 원서 언제 내?")
    assert period in text and "GPT 참고" not in text
