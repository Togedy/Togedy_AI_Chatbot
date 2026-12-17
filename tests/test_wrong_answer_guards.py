"""Regression guards for wrong answers found in the 2026-12-14 user-style review."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_schedule_words_do_not_imply_quota_topic():
    from question_plan import build_question_plan
    from generate_answers import apply_explicit_followup_rules
    plan = build_question_plan("성균관대 정시 전형일정 원서접수 모집일정 2026학년도 기준으로 알려줘",
                               {"UNI": ["성균관대"], "TYPE": ["정시"], "KEYWORD": ["전형일정"]})
    assert plan.topics == ["전형일정"]
    assert "모집인원" in build_question_plan("서울대 정원 몇이야").topics
    assert apply_explicit_followup_rules("일정 원서접수", {})["KEYWORD"] == ["모집일정"]


def test_reference_answer_drops_unverified_dates_and_eligibility():
    from llm.reference_answer import _drop_unverified_claims as drop
    assert "9월" not in drop("원서접수 기간은 2026년 9월 10일부터 9월 14일까지입니다. 입학처에서 확인해 보세요.")
    assert drop("검정고시 출신도 지원할 수 있습니다. 하지만 세부 사항은 입학처에서 확인해 주세요.") == "세부 사항은 입학처에서 확인해 주세요."
    assert "발표" not in drop("2026학년도 일정은 아직 공식적으로 발표되지 않았습니다. 입학처 공지를 확인해 보세요.")
    assert "130명" not in drop("컴퓨터학부는 130명을 뽑아요. 학과 홈페이지도 보세요.")


SKKU_ROWS = ("원서접수\n2027. 1. 4.(월) ~ 1. 7.(목) 18:00까지\n• 홈페이지\n"
             "온라인입력\n2027. 1. 4.(월) ~ 1. 8.(금) 14:00까지\n"
             "서류제출\n2027. 1. 4.(월) ~ 1. 8.(금) 14:00까지\n")


@pytest.mark.parametrize("claim, ok", [
    ("원서접수는 2027년 1월 4일(월)부터 시작하여 1월 8일(금) 14:00에 마감됩니다.", False),
    ("원서접수는 2027년 1월 4일(월)부터 1월 7일(목) 18:00까지입니다.", True),
    ("원서접수는 1. 4.(월) ~ 1. 7.(목) 18:00까지이고, 서류제출은 1. 8.(금) 14:00까지입니다.", True),
])
def test_application_deadline_must_come_from_its_own_row(claim, ok):
    from llm.calendar_evidence import calendar_claim_matches
    assert calendar_claim_matches(claim, SKKU_ROWS) is ok


def test_absence_of_practical_exam_needs_explicit_source():
    from llm.evidence import _relations_match
    source = ["미술대학 실기평가 2027. 1. 19.(화) ~ 1. 21.(목)"]
    assert not _relations_match("미술대학의 정시 전형에서는 실기 평가가 없습니다.", source)
    assert _relations_match("디자인학과는 실기고사 없이 선발합니다.", ["디자인학과 실기고사 없음 수능 100"])


def test_schedule_question_reaches_the_dated_schedule_page():
    from search_and_export import score_pages, split_text_into_labeled_pages, load_doc_text
    pages = split_text_into_labeled_pages(load_doc_text(str(ROOT / "university/hanyang/2027/susi_text.txt")))
    ranked = score_pages([p["text"] for p in pages], ["전형일정"], k=3)
    assert {pages[i]["label"] for i, _ in ranked[:2]} <= {6, 8, 9}


def test_skku_schedule_page_is_not_skipped_as_a_forms_page():
    from search_and_export import score_pages, split_text_into_labeled_pages, load_doc_text
    pages = split_text_into_labeled_pages(load_doc_text(str(ROOT / "university/skku/2027/jungsi_text.txt")))
    ranked = score_pages([p["text"] for p in pages], ["전형일정"], k=1)
    assert pages[ranked[0][0]]["label"] == 10


def test_application_deadline_is_not_taken_from_document_submission():
    from llm.calendar_evidence import calendar_claim_matches
    source = "「학교생활기록부 대체 서식」은 지정된 서류제출 기간 [1. 4.(월) 10:00 ~ 1. 8.(금) 14:00] 내에 제출"
    assert not calendar_claim_matches("원서접수는 1월 4일(월) 10:00부터 1월 8일(금) 14:00까지 진행됩니다.", source)
    assert calendar_claim_matches("서류제출은 1월 4일(월) 10:00부터 1월 8일(금) 14:00까지예요.", source)


def test_document_year_is_not_required_on_the_quoted_page():
    import json
    from llm.evidence import validate_document_answer
    page = "수시 전형일정 인터넷 원서접수 : 9. 8.(화) 10:00 ~ 9. 11.(금) 18:00 (전 전형 공통)"
    raw = json.dumps({"claims": [{"text": "2027학년도 한양대 수시 원서접수 기간은 2026년 9월 8일(화) 10:00부터 9월 11일(금) 18:00까지입니다.",
                                  "evidence_ids": ["p8-b0"]}]}, ensure_ascii=False)
    bank = {"p8-b0": {"page": 8, "text": page}}
    assert validate_document_answer(raw, {8: page}, blocks=bank, university="한양대", requested_topics=["전형일정"],
                                    academic_year=2027)[1] == [8]
    # Another year is still a number the page does not contain.
    wrong = raw.replace("2026년", "2025년")
    assert validate_document_answer(wrong, {8: page}, blocks=bank, university="한양대", requested_topics=["전형일정"],
                                    academic_year=2027)[1] == []


def test_reviewer_quote_may_restate_subject_but_not_numbers():
    from llm.semantic_review import _quote_found
    source = "원서접수\n2027. 1. 4.(월) ~ 1. 7.(목) 18:00까지\n• 홈페이지"
    assert _quote_found("성균관대학교 정시 원서접수는 2027. 1. 4.(월) ~ 1. 7.(목) 18:00까지입니다.", source)
    assert not _quote_found("원서접수는 2027. 1. 4.(월) ~ 1. 8.(금) 14:00까지입니다.", source)
