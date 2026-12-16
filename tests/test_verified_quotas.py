"""Quotas come from checked columns, never from the enrollment column."""
import csv
import re

import pytest

import generate_answers as answers
from llm.document_pipeline import answer_with_plan
from llm.evidence import _is_enrollment_not_quota
from llm.quota_tables import MERGED_ROWS, SCHEMAS, _name, _number, _row_name, department_quota, merged_rows
from llm.reviewed_facts import ROOT
from llm.reviewed_topics import load_topics, render_topic, scope_tracks, select_topic
from question_plan import build_question_plan
from search_and_export import is_next_year_notice


def ask(question):
    return answer_with_plan(question, None, None, None, "", "", ner_override=build_question_plan(question).ner())


@pytest.mark.all_years
@pytest.mark.parametrize("question, expected, forbidden", [
    ("한양대 정시 컴퓨터소프트웨어학부 몇명 뽑아?", "나군 수능 66명", "130명"),
    ("한양대 수시 컴퓨터소프트웨어학부 모집인원", "모두 64명", "130명"),
    ("고려대 정시 경영학과 모집인원", "가군 일반전형 73명", "320명"),
    ("연세대 정시 경영학과 모집인원", "가군 일반전형 113명", "215명"),
    ("서강대 정시 경영학부 몇명 뽑아", "나군 수능(일반) 90명", "247명"),
    ("성균관대 정시 경영학과 모집인원", "나군 일반전형 77명", None),
    ("건국대 정시 컴공 모집인원", "가군 KU일반학생 32명", "70명"),
    ("서강대 수시 학생부교과 전형 알려주세요", "학생부교과 성적 100%", "서류평가"),
    ("서강대 학종 수능최저 있어?", "수능최저가 없어요", "등급 합"),
    ("고대 정시 교과우수전형 알려줘", "수능 80% + 학생부 20%", None),
    ("고려대 정시 모집인원", "모두 1,625명", None),
    ("2026학년도 서강대 정시 모집인원", "622명", "1,647"),
    ("2026학년도 한양대 수시 모집인원", "1,708명", "2,988"),
    ("서울대 정시 경영 모집인원", "경영대학: 정원 내 일반전형 54명", None),
    ("2026학년도 고려대 정시 경영대학 모집인원", "가군 일반전형 78명", "320명"),
    ("성균관대 논술 전형 어떻게 뽑아요", "논술 100%", "면접"),
    ("건대 정시 국문과 몇명 뽑아?", "농어촌학생(정원 외) 1명", "30명"),
    ("한양대 정시 경영 모집인원", "나군 수능 71명", "193명"),
    ("고려대 정시 의대 모집인원", "가군 일반전형", None),
    ("2026학년도 연세대 정시 경영학과 모집인원", "가군 일반전형 117명", "216명"),
    ("2026학년도 한양대 수시 컴퓨터소프트웨어학부 모집인원", "모두 66명", "130명"),
    ("2026학년도 고려대 정시 경영학과 모집인원", "가군 일반전형 78명", "320명"),
    ("2026학년도 서강대 정시 경영학부 모집인원", "나군 수능(일반) 84명", "247명"),
    ("한양대 정시 건축학부 모집인원", "가군 수능 18명", "39명"),
    ("2026학년도 고려대 정시 모집인원", "모두 1,796명", None),
    ("서강대 정시 모집인원", "623명", "1,647"),
    ("서강대 수시 모집인원", "모두 1,044명", "1,647"),
    ("연세대 수시 모집인원", "2,075명", None),
    ("서울대 정시 모집인원", "1,374명", None),
    ("서울대 정시 영어 반영 어떻게 해?", "2등급 0.5점", None),
    ("건국대 정시 수능 몇 퍼센트야", "수능 60% + 실기 40%", None),
    ("연세대 수시 면접 있어요?", "면접 40%", "500%"),
])
def test_answer_uses_the_checked_table(monkeypatch, question, expected, forbidden):
    monkeypatch.setattr(answers, "call_llm", lambda **kw: pytest.fail("A checked table needs no model call"))
    result = ask(question)
    assert expected in result["answer"]
    assert forbidden is None or forbidden not in result["answer"]
    year = "2026학년도" if "2026" in question else "2027학년도"
    assert year in result["answer"] and result["sources"]


def test_transcribed_skku_table_matches_the_printed_totals():
    with open(ROOT / "university/skku/2027/susi_quota_transcribed.csv", encoding="utf-8-sig", newline="") as stream:
        rows = [[int(c or 0) for c in r[2:]] for r in list(csv.reader(stream))[1:]]
    assert all(sum(r[:11]) == r[11] for r in rows)
    assert [sum(c) for c in zip(*rows)] == [329, 589, 28, 196, 3, 155, 419, 172, 204, 21, 75, 2191, 187]


@pytest.mark.parametrize("document, major, tracks, expected", [
    ("hanyang/2027/jungsi", "건축학부", [], [("건축학부(5년제)", ["가군 수능 18명"])]),
    ("hanyang/2027/susi", "정책학과", ["논술"], [("정책학과", ["논술 4명"])]),
    ("hanyang/2027/jungsi", "전기생체공학부", [], [
        ("전기·생체공학부 (전기공학전공)", ["나군 수능 27명"]), ("전기·생체공학부 (바이오메디컬공학전공)", ["가군 수능 12명"])]),
    ("hanyang/2027/jungsi", "반도체공학과", [], [("반도체공학과", ["나군 수능(정원 외) 8명"])]),
    ("hanyang/2027/jungsi", "독어독문학과", [], [("독어독문학과", ["모집인원이 없어요"])]),
    ("skku/2027/jungsi", "교육학과", [], [("교육학과", ["다군 학생부위주 일반전형 10명", "다군 장애인등(정원 외) 1명"])]),
    ("skku/2027/susi", "경영학과", ["논술"], [("경영학과", ["논술(언어형) 20명", "논술(수리형) 5명"])]),
    ("yonsei/2027/susi", "독어독문학과", ["논술"], [("독어독문학과", ["논술전형 4명"])]),
    ("konkuk/2027/susi", "현대미술학과", [], [("현대미술학과", ["모집인원이 없어요"])]),
])
def test_merged_and_split_departments(document, major, tracks, expected):
    assert department_quota(ROOT / f"university/{document}_text.txt", [major], tracks)[0] == expected


def test_merged_rows_are_dropped_when_their_page_changes(tmp_path):
    import json
    entries = json.loads(MERGED_ROWS.read_text(encoding="utf-8"))
    assert all(merged_rows(e["document"], ROOT) for e in entries["pages"])
    key = entries["pages"][0]["document"]
    for entry in entries["pages"]:
        entry["sha256"] = "0" * 64
    index = tmp_path / "rows.json"
    index.write_text(json.dumps(entries), encoding="utf-8")
    assert merged_rows(key, ROOT, index) == []


@pytest.mark.parametrize("name, totals", [
    ("2027/jungsi", [1647, 513, 110]), ("2027/susi", [1647, 180, 494, 74, 85, 34, 171]),
    ("jungsi", [1647, 510, 112]), ("susi", [1647, 180, 565, 85, 36, 172])])
def test_transcribed_sogang_tables_match_the_printed_totals(name, totals):
    # Printed: 1,647 enrollment, and 623 for the two 정시 groups (513 + 110).
    with open(ROOT / f"university/sogang/{name}_quota_transcribed.csv", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    assert [sum(_number(r[c]) or 0 for r in rows) for c in range(2, len(rows[0]))] == totals


@pytest.mark.all_years
def test_hakjong_minimum_separates_its_tracks():
    plan = build_question_plan("고대 학종 수능최저 있어?")
    record = scope_tracks(select_topic(load_topics(), plan, "고려대", "수시", "수능최저"), plan.tracks)
    text = render_topic(record)
    assert "학업우수전형에만" in text and "적용하지 않아요" in text
    assert "논술전형" not in text


@pytest.mark.all_years
@pytest.mark.parametrize("question", [
    "서울대 정시 경영 모집인원", "한양대 정시 가군 모집인원", "고려대 정시 농어촌 모집인원"])
def test_total_is_not_given_for_part_of_the_university(question):
    plan = build_question_plan(question)
    assert select_topic(load_topics(), plan, plan.universities[0], "정시", "모집인원") is None


@pytest.mark.all_years
def test_art_question_does_not_get_the_general_overview():
    plan = build_question_plan("실기 없는 미대 전형 있어?")
    assert select_topic(load_topics(), plan, "건국대", "수시", "전형방법") is None


@pytest.mark.parametrize("key, totals", [
    ("korea/2027/jungsi", [1030, 595]),
    ("korea/2027/susi", [650, 903, 523, 201, 20, 10, 351, 55]),
    ("yonsei/2027/jungsi", [1395, 120]),
    ("yonsei/2027/susi", [512, 766, 175, 79, 120, 195, 288, 38]),
    ("konkuk/2027/jungsi", [545, 467, 318, 24, 35, 5, 34, 39, 5]),
    ("konkuk/2027/susi", [345, 903, 79, 22, 328, 15, 10, 13, 165]),
    ("hanyang/2027/jungsi", [541, 87, 611, 8, 50]),
    ("hanyang/2027/susi", [340, 300, 496, 138, 113, 5, 158, 229, 110]),
    ("skku/2027/jungsi", [615, 673, 175]),
    ("hanyang/jungsi", [548, 86, 49, 28, 24, 612, 10, 28, 14, 13]),
    ("hanyang/susi", [335, 199, 599, 120, 118, 157, 229, 108]),
    ("korea/jungsi", [1198, 598]),
    ("korea/susi", [651, 871, 530, 199, 20, 10, 350, 55]),
    ("yonsei/jungsi", [1565, 120]),
    ("yonsei/susi", [529, 729, 255, 196, 335, 158]),
    ("konkuk/jungsi", [416, 566, 226, 18, 39, 7, 27, 44, 8]),
    ("konkuk/susi", [477, 870, 80, 22, 328, 25, 13, 130]),
    ("skku/jungsi", [704, 833, 118]),
    ("skku/susi", [315, 406, 24, 236, 155, 416, 182, 204, 23, 83]),
])
def test_readable_departments_add_up_to_the_printed_totals(key, totals):
    """Every department is read through department_quota, so a lost row shows up here."""
    document = f"university/{key}_text.txt"
    pages, name_column, columns, _ = SCHEMAS[document]
    with open(ROOT / document.replace("_text.txt", "_tables.csv"), encoding="utf-8-sig", newline="") as stream:
        names = {_name(_row_name([v or "" for k, v in r.items() if k not in ("Page", None)], name_column))
                 for r in csv.DictReader(stream) if int(r["Page"]) in pages}
    names |= {_name(name) for _, name, _ in merged_rows(document, ROOT)}
    units = {}
    glued = ("전공예약건설환경공학부", "연기연기예술학과연출", "한국무용무용발레학과컨템포러리댄스")  # Read from merged_rows.
    for name in names - {"", *glued}:
        for unit, facts in department_quota(ROOT / document, [name])[0]:
            if not re.search(r"합\s*계|총\s*계", unit):
                units[unit] = facts
    found = {label: 0 for label in columns.values()}
    for facts in units.values():
        for fact in facts:
            label, _, count = fact.removesuffix("명").rpartition(" ")
            if label.removesuffix("(정원 외)") == "학생부종합(특성화고졸재직자)":
                label = label.removesuffix("(정원 외)")
            # A contract department is printed outside the total of an ordinary column.
            if label in found:
                found[label] += int(count)
    assert list(found.values()) == totals


def test_track_limits_the_department_columns():
    found, pages = department_quota(ROOT / "university/hanyang/2027/susi_text.txt", ["컴퓨터소프트웨어학부"], ["논술"])
    assert found == [("컴퓨터소프트웨어학부", ["논술 10명"])] and pages == [10]
    assert department_quota(ROOT / "university/hanyang/2027/susi_text.txt", ["없는학과"]) == ([], [])


def test_enrollment_column_is_rejected_as_a_quota():
    page = "모집단위\n(학과/부)\n전체\n모집\n인원\n<가>군\n수능\n건축공학부\n38\n17\n자연\n합계\n3,020\n541"
    assert _is_enrollment_not_quota("건축공학부의 모집인원은 38명입니다.", [page])
    assert _is_enrollment_not_quota("모집인원은 총 3,020명입니다.", [page])
    assert not _is_enrollment_not_quota("건축공학부의 모집인원은 17명입니다.", [page])


def test_next_year_preview_pages_are_not_evidence():
    assert is_next_year_notice("▣ 2028학년도 수시모집 예고사항 ▣\n2027학년도 전형", 2027)
    assert not is_next_year_notice("2027학년도 수시모집 주요 변경사항\n2026학년도", 2027)
