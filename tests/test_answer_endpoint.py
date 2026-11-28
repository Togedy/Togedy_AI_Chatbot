from unittest.mock import Mock

import pytest

import main


@pytest.mark.parametrize(("body", "error_field"), [
    ([1], "JSON 객체"),
    ({"question_1": 123}, "question_1"),
    ({"question_1": "질문", "question_2": []}, "question_2"),
    ({"question_1": "질문", "first": "false"}, "first"),
    ({"question_1": "질문", "NER": "연세대"}, "NER"),
    ({"question_1": "질문", "NER_Keyword": ["연세대"]}, "NER_Keyword"),
])
def test_answer_rejects_invalid_payload(monkeypatch, body, error_field):
    run_turn = Mock()
    run_followup = Mock()
    monkeypatch.setattr(main, "run_turn", run_turn)
    monkeypatch.setattr(main, "run_followup_turn", run_followup)

    response = main.app.test_client().post("/answer", json=body)

    assert response.status_code == 400
    assert error_field in response.json["error"]
    run_turn.assert_not_called()
    run_followup.assert_not_called()


def test_answer_routes_boolean_followup_with_legacy_ner(monkeypatch):
    run_followup = Mock(return_value=("답변", "답변 생성", {}, [], {}))
    monkeypatch.setattr(main, "run_followup_turn", run_followup)
    ner = {"UNI": ["연세대"]}
    response = main.app.test_client().post("/answer", json={
        "question_1": " 연세대 수시 ",
        "question_2": " 모집인원 ",
        "first": False,
        "NER_Keyword": ner,
    })

    assert response.status_code == 200
    assert response.json["answer"] == "답변"
    run_followup.assert_called_once_with("연세대 수시", "모집인원", ner)
