"""Deterministic answers for date-sensitive admission questions."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo


KST = ZoneInfo("Asia/Seoul")

# Announced by the Ministry of Education. Keys are the calendar year in which
# the exam is held, not the academic year printed on the exam name.
CSAT_DATES = {
    2026: date(2026, 11, 19),  # 2027학년도 수능
    2027: date(2027, 11, 18),  # 2028학년도 수능
}

MOE_CSAT_SOURCE = "https://www.moe.go.kr/boardCnts/viewRenew.do?boardID=294&boardSeq=100526&lev=0&m=020402&opType=N&s=moe&statusYN=W"

# 건국대 서울 입학처 2027학년도 편입학 모집요강, 원서접수 절차 및 전형일정.
# 공지: https://admission.konkuk.ac.kr/nctgrBbs/admission/4/6282/1212887/artclView.do
# 원문 사본: https://tunatransfer.co.kr/wp-content/uploads/2026/11/konkuk-2027-transfer-guide.pdf
TRANSFER_PERIODS = {
    ("건국대", 2027): (
        datetime(2026, 12, 1, 10), datetime(2026, 12, 3, 17),
        "서울캠퍼스", "원서를 작성한 뒤 전형료 결제까지 마쳐야 접수가 완료돼요. 마감 전에 결제할 시간도 남겨 두세요.",
    ),
}


def today_kst() -> date:
    return datetime.now(KST).date()


def transfer_application_answer(plan):
    text = _compact(plan.question)
    if not any(word in text for word in ("원서", "접수", "지원기간", "지원마감")) or not any(
        word in text for word in ("기간", "마감", "언제", "날짜", "며칠", "몇일", "몇시", "일정", "시작")
    ):
        return None
    if any(word in text for word in ("글로컬", "글로벌캠퍼스", "충주", "외국인", "재외국민", "서류접수")):
        return None
    current = today_kst()
    year = re.search(r"(20\d{2})(학년도?|년)", text)
    academic_year = current.year + int(current.month >= 3)
    if year:
        academic_year = int(year[1]) + int(year[2] == "년")
    lines = []
    for uni in plan.universities:
        period = TRANSFER_PERIODS.get((uni, academic_year))
        if not period:
            return None
        opens, closes, campus, note = period
        def stamp(dt):
            weekday = "월화수목금토일"[dt.weekday()]
            half = "오전" if dt.hour < 12 else "오후"
            return f"{dt.month}월 {dt.day}일({weekday}) {half} {dt.hour % 12 or 12}시"
        lines.append(f"{academic_year}학년도 {uni} {campus} 편입학 원서는 {opens.year}년 {stamp(opens)}부터 "
                     f"{stamp(closes)}까지 온라인으로 접수할 수 있어요. {note}")
    return "\n".join(lines) or None


# Require an explicit year and a range attached directly to the application
# label. Dates elsewhere on the page may refer to documents or interviews.
_STAMP = r"\.(?:\([월화수목금토일]\))?(?:\d{1,2}:\d{2})?"
_APPLICATION_RANGE = re.compile(
    r"원서접수(?:기간)?[:：]?(?:전체전형)?(20\d{2})\.(\d{1,2})\.(\d{1,2})"
    + _STAMP + r"[~～∼](?:(20\d{2})\.)?(\d{1,2})\.(\d{1,2})" + _STAMP
)


def _week_matches(path, uni, round_name, start, end):
    source = re.sub(r"[\s\x07]+", "", path.read_text(encoding="utf-8"))
    matches = []
    for match in _APPLICATION_RANGE.finditer(source):
        y, m, d, y2, m2, d2 = match.groups()
        try:
            opens = date(int(y), int(m), int(d))
            closes = date(int(y2 or y), int(m2), int(d2))
        except ValueError:
            continue
        if opens <= closes and opens <= end and closes >= start:
            matches.append(f"- {uni} {round_name} ({opens:%m.%d}~{closes:%m.%d})")
    return matches


def weekly_applications(universities, rounds, *, today=None):
    from admission_year import document_paths
    from utils.mapping_loader import load_slugmap

    current = today or today_kst()
    start = current - timedelta(days=current.weekday())
    end = start + timedelta(days=6)
    week = f"{start:%Y.%m.%d}~{end:%m.%d}"
    mapping = load_slugmap()
    matches = []
    if not rounds or "편입" in rounds:
        for (uni, _), (opens, closes, campus, _) in TRANSFER_PERIODS.items():
            if (not universities or uni in universities) and opens.date() <= end and closes.date() >= start:
                matches.append(f"- {uni} {campus} 편입 ({opens:%m.%d}~{closes:%m.%d})")
    for uni, slug in mapping["UNI_SLUG"].items():
        if universities and uni not in universities:
            continue
        for round_name, stem in mapping["TYPE_SLUG"].items():
            if rounds and round_name not in rounds:
                continue
            for path in document_paths(slug, stem):
                if path.is_file():
                    matches.extend(_week_matches(path, uni, round_name, start, end))
    if matches:
        return f"제가 확인한 모집요강에 따르면 이번 주({week})에는 아래 대학에 원서를 낼 수 있어요.\n" + "\n".join(dict.fromkeys(matches))
    return f"이번 주({week})에 원서를 받는 대학은 제가 확인한 모집요강에서는 찾지 못했어요. 지원을 준비 중이라면 대학 입학처의 최신 원서접수 공지도 확인해 보세요."


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def is_current_date_question(text: str) -> bool:
    compact = _compact(text)
    patterns = (
        "오늘날짜", "오늘며칠", "오늘몇일", "오늘이몇월며칠", "오늘몇월며칠",
        "현재날짜", "현재며칠", "지금날짜", "지금며칠", "지금몇월며칠",
    )
    return any(pattern in compact for pattern in patterns)


def is_csat_date_question(text: str) -> bool:
    compact = _compact(text)
    if not any(term in compact for term in ("수능", "대학수학능력시험")):
        return False
    return any(term in compact for term in ("언제", "날짜", "며칠", "몇일", "얼마", "남았", "디데이", "d-day", "d데이"))


def _requested_exam_year(text: str, today: date) -> int:
    match = re.search(r"(20\d{2})\s*(학)?년", text or "")
    if match:
        year = int(match.group(1))
        # “2027학년도 수능” is held in 2026, while “2027년 수능” is held in 2027.
        if match.group(2) or "학년도" in (text or ""):
            return year - 1
        return year

    if today.year in CSAT_DATES and today <= CSAT_DATES[today.year]:
        return today.year
    future_years = sorted(year for year, exam_date in CSAT_DATES.items() if exam_date > today)
    return future_years[0] if future_years else today.year


def answer_calendar_question(text: str, *, today: Optional[date] = None) -> Optional[str]:
    """Return a factual answer for supported date questions, otherwise None."""
    current = today or today_kst()

    if is_current_date_question(text):
        weekdays = "월화수목금토일"
        return f"오늘은 {current.year}년 {current.month}월 {current.day}일 {weekdays[current.weekday()]}요일입니다."

    if not is_csat_date_question(text):
        return None

    exam_year = _requested_exam_year(text, current)
    exam_date = CSAT_DATES.get(exam_year)
    if exam_date is None:
        return "요청하신 연도의 수능 시행일은 현재 등록된 공식 일정에서 확인할 수 없습니다. 교육부 또는 한국교육과정평가원 공고를 확인해 주세요."

    academic_year = exam_year + 1
    days = (exam_date - current).days
    date_text = f"{exam_date.year}년 {exam_date.month}월 {exam_date.day}일"
    if days > 0:
        timing = f"오늘({current.year}년 {current.month}월 {current.day}일) 기준으로 {days}일 남았습니다."
    elif days == 0:
        timing = "오늘이 수능 시험일입니다."
    else:
        timing = f"해당 시험은 {-days}일 전에 시행됐습니다."

    return f"{academic_year}학년도 수능은 {date_text}에 시행됩니다. {timing} 교육부 발표 기준입니다."
