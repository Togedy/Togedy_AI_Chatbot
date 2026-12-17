"""Plain student questions are routed without needless clarification."""
import pytest

from llm.clarification import clarification_answer
from question_plan import build_question_plan, local_response


@pytest.mark.parametrize("question, topic", [
    ("연대 정시 언제 원서내요?", "전형일정"),
    ("고대 학종 수능최저 있어?", "수능최저"),
    ("성균관대 논술 전형 어떻게 뽑아요", "전형방법"),
    ("서강대 수시 학생부교과 전형 알려주세요", "전형방법"),
    ("연세대 수시 면접 있어요?", "전형방법"),
    ("서울대 정시 영어 반영 어떻게 해?", "영어등급"),
    ("서울대 수시 지역균형 면접 어떻게 봐?", "전형방법"),
    ("건국대 정시 수능 몇 퍼센트야", "전형방법"),
    ("서강대 정시 검정고시도 지원 가능해?", "지원자격"),
])
def test_clear_questions_are_not_asked_again(question, topic):
    plan = build_question_plan(question)
    assert plan.topics == [topic]
    assert plan.rounds
    assert clarification_answer(plan) is None


def test_how_to_select_is_not_a_quota_question():
    assert "모집인원" not in build_question_plan("성균관대 논술 전형 어떻게 뽑아요").topics
    assert build_question_plan("한양대 정시 몇명 뽑아?").topics == ["모집인원"]


def test_interview_date_is_a_schedule_question():
    assert build_question_plan("한양대 수시 면접 언제야").topics == ["전형일정"]


def test_track_without_topic_keeps_previous_topic():
    assert build_question_plan("KU일반학생은?").topics == []


def test_weekly_question_without_the_word_application_period():
    assert build_question_plan("이번주에 원서 낼 수 있는 대학 있어?").intent == "weekly_applications"


@pytest.mark.parametrize("question, name", [
    ("카이스트 수시 모집인원 알려줘", "카이스트"),
    ("중앙대학교 수시 일정", "중앙대"),
])
def test_unregistered_university_is_named(question, name):
    plan = build_question_plan(question)
    answer, decision = local_response(plan)
    assert plan.intent == "unsupported_university"
    assert answer.startswith(name) and "연세대" in answer and decision == "답변 생성"


def test_motivation_question_gets_study_support():
    plan = build_question_plan("공부 너무 하기 싫어요 어떻게 해야 돼요")
    answer, _ = local_response(plan)
    assert plan.intent == "study" and "대학" not in answer


def test_grade_feasibility_is_counseling():
    plan = build_question_plan("내신 3등급인데 서울대 갈 수 있어요?")
    answer, _ = local_response(plan)
    assert plan.intent == "counseling" and "합격 가능성" in answer
