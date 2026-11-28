from datetime import date

import main
from admission_calendar import weekly_applications
from llm.table_evidence import calendar_table_answer
from settings import UNIVERSITY_DIR
from generate_answers import answer_one, load_page_text


def test_week_overlaps_corpus_application_period():
    answer = weekly_applications(["건국대"], ["수시"], today=date(2025, 9, 13))
    assert "건국대 수시 (09.09~09.12)" in answer
    assert "정시" not in answer


def test_application_deadline_only_returns_application_row():
    path = str(UNIVERSITY_DIR / "konkuk/susi_text.txt")
    answer, pages = calendar_table_answer(path, {19: load_page_text(path, 19)}, events=["원서접수"])
    assert pages == [19]
    assert "17:00" in answer and len(answer.splitlines()) == 1
    assert "원서접수" in answer and "서류제출" not in answer


def test_reviewed_schedule_only_shows_requested_event():
    result = answer_one("연세대 정시 원서접수 기간", None, None, None, "", "")
    assert "2025.12.29." in result["answer"]
    assert "면접" not in result["answer"] and "서류" not in result["answer"]


def test_reported_conversation(monkeypatch):
    import admission_calendar
    import generate_answers
    monkeypatch.setattr(admission_calendar, "today_kst", lambda: date(2026, 11, 28))
    monkeypatch.setattr(main, "get_pipeline", lambda: main.Pipeline(None, None, None, "", "", ""))
    monkeypatch.setattr(generate_answers, "_extract_ner_direct", lambda *args: {})
    client = main.app.test_client()
    weekly = "이번 주 원서 접수하는 대학이 어디인가요?"
    response = client.post("/answer", json={"question_1": weekly}).get_json()
    assert response["reply"] is False and "11.23~11.29" in response["answer"]
    study = client.post("/answer", json={"first": False, "question_1": weekly,
                        "question_2": "제게 맞는 공부법을 알고 싶어요", "NER": response["NER"]}).get_json()
    assert "복습" in study["answer"] and "대학" not in study["answer"]
    transfer = "건국대학교 편입 원서 접수 기간이 궁금해요"
    for body in ({"question_1": transfer},
                 {"first": False, "question_1": transfer, "question_2": "수시", "NER": {"UNI": ["건국대"]}}):
        response = client.post("/answer", json=body).get_json()
        assert response["reply"] is False
        assert "2027학년도 건국대 서울캠퍼스 편입학" in response["answer"]
        assert "2026년 12월 1일(화) 오전 10시부터 12월 3일(목) 오후 5시까지" in response["answer"]
        assert "전형료 결제" in response["answer"]
        assert "수시" not in response["answer"] and "정시" not in response["answer"]


def test_pdf_study_conversation(monkeypatch):
    monkeypatch.setattr(main, "get_pipeline", lambda: main.Pipeline(None, None, None, "", "", ""))
    client = main.app.test_client()
    previous = "제게 맞는 공부법을 알고 싶어요"
    result = client.post("/answer", json={"question_1": previous}).get_json()
    assert not result["reply"]
    for question in ("단국대 천안 미술학부 정시", "단국대 천안", "단국대 청안", "단국대 천안 / 정시 : 미술학부 /공부법"):
        result = client.post("/answer", json={
            "first": False, "question_1": previous, "question_2": question, "NER": result["NER"],
        }).get_json()
        assert not result["reply"]
        assert result["NER"] == {"UNI": ["단국대"], "TYPE": ["정시"], "KEYWORD": ["천안", "미술학부", "공부법"]}
        assert "단국대 천안 미술학부 정시" in result["answer"] and "실기" in result["answer"]
        previous = question
