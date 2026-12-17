"""2027 early-round method and minimum tables, checked against the guides by hand."""
import pytest

import generate_answers as answers
from llm.reviewed_topics import load_topics, scope_tracks, select_topic
from question_plan import build_question_plan

pytestmark = pytest.mark.all_years
UNIVERSITIES = ("서울대", "연세대", "고려대", "서강대", "성균관대", "한양대", "건국대")


def ask(question):
    return answers.answer_one(question, None, None, None, "", "")["answer"]


def table(question, topic):
    plan = build_question_plan(question)
    record = select_topic(load_topics(), plan, plan.universities[0], plan.rounds[0], topic)
    return scope_tracks(record, plan.tracks) if record else None


def test_seoul_clarification_only_offers_tracks_that_exist():
    text = ask("서울대 경영학과 전형방법")
    assert "지역균형전형·일반전형" in text and "논술" not in text and "학생부교과" not in text
    assert "논술" in ask("연세대 경영학과 전형방법")


@pytest.mark.parametrize("university", UNIVERSITIES)
@pytest.mark.parametrize("track", ("학생부종합", "학생부교과", "논술"))
def test_every_offered_track_has_a_verified_method(university, track):
    record = table(f"{university} 경영학과 {track} 전형방법", "전형방법")
    assert record and record["rows"]


@pytest.mark.parametrize("university", UNIVERSITIES)
def test_minimums_are_registered_for_every_university(university):
    assert table(f"{university} 경영학과 최저 몇 등급이야?", "수능최저")


@pytest.mark.parametrize("question,expected", [
    ("한양대 의대 논술 최저 알려줘", "논술 의예과: 국어·수학·영어·탐구(2개 과목 평균) 중 3개 영역 등급 합 4 이내"),
    ("건국대 수의예과 논술 최저", "중 3개 등급 합 4 이내"),
    # The guide also previews 2028, when this track gains a minimum.
    ("연세대 논술 수능 최저 있어?", "연세대 2027학년도 논술전형에는 수능최저가 없어요."),
    ("서울대 논술 최저 알려줘", "서울대에는 논술전형이 없어요."),
])
def test_minimum_answers(question, expected):
    assert expected in ask(question)


def test_uncovered_university_is_not_asked_for_grades():
    text = ask("홍대 미대 실기 없이 갈 수 있어?")
    assert "모집요강에 없어서" in text and "현재 성적" not in text
