"""Preserve explicit one-column schedule rows and start/end time relations."""
import re


DATE_LINE = re.compile(r"^(?:20\d{2}\.\s*)?\d{1,2}\.\s*\d{1,2}\.[0-9가-힣\s().:~～\-]*$")
EVENT = re.compile(
    r"^(?:(?:인터넷)?(?:지원서|원서)접수(?:\(인터넷접수\))?|온라인입력|서류제출(?:\(해당자\))?|학교장추천확인|"
    r"1단계합격자발표|2단계전형료납부|합격자발표|합격자등록\(온라인문서등록\)|"
    r"\d차충원합격자(?:발표|등록\(온라인문서등록\))|합격자최종등록\(등록금납부\))$"
)


def schedule_rows(source):
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    rows = []
    for label, value in zip(lines, lines[1:]):
        label = label.rstrip("*†")
        if EVENT.fullmatch(re.sub(r"\s+", "", label)) and DATE_LINE.fullmatch(value):
            rows.append((label, value))
    return rows


def calendar_text_answer(pages, tracks=()):
    for page, source in pages.items():
        if "입학전형 일정표" not in source:
            continue
        scopes = list(dict.fromkeys(re.findall(r"학생부종합전형\([^\n)]+\)", source)))
        if len(scopes) != 1 or (tracks and not all(t in scopes[0] for t in tracks)):
            continue
        rows = schedule_rows(source)
        if len(rows) < 3:
            continue
        return (
            f"모집요강 원문 일정 발췌 (PDF {page}쪽)\n적용 전형: {scopes[0]}\n"
            + "\n".join(f"- {label}: {value}" for label, value in rows)
            + "\n해당 전형의 원문에서 확인한 일정이며 다른 전형에는 그대로 적용하지 않아요.",
            [page],
        )
    return "", []


_CLAIM_LABEL = re.compile(r"(?:지원서|원서)\s*접수|서류\s*제출")
_KOREAN_DATE = re.compile(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일|(?<![\d.])(\d{1,2})\.\s*(\d{1,2})\.")


def _dates(text):
    text = re.sub(r"20\d{2}\s*(?:년|\.)\s*", "", text)
    return [(int(a or c), int(b or d)) for a, b, c, d in _KOREAN_DATE.findall(text)]


def _label_key(label):
    key = re.sub(r"\s+|인터넷|\(.*", "", label)
    return "원서접수" if key.endswith("접수") else key


_SOURCE_LABEL = re.compile(r"(?:지원서|원서)\s*접수|서류\s*제출|온라인\s*입력|면접|합격자\s*발표|등록")


def _deadline_context_matches(name, segment, sources):
    """Without a parsed schedule row, the claimed closing time must appear in
    the source next to the same event, not next to 서류제출 or 온라인입력."""
    closing = re.findall(r"(\d{1,2}:\d{2})\s*(?:에\s*)?(?:까지|마감|종료)", segment)
    if not closing:
        return True
    labels_seen = set()
    for match in re.finditer(re.escape(closing[-1]), sources):
        window = sources[max(0, match.start() - 80):match.start()]
        found = list(_SOURCE_LABEL.finditer(window))
        if found:
            labels_seen.add(_label_key(found[-1][0]))
    return not labels_seen or name in labels_seen


def calendar_claim_matches(text, sources):
    """Reject a claimed deadline taken from another row, or an opening time
    given as the closing time (e.g. 원서접수 vs 온라인입력 on the same table)."""
    labels = list(_CLAIM_LABEL.finditer(text))
    rows = schedule_rows(sources)
    for index, match in enumerate(labels):
        segment = text[match.end():labels[index+1].start() if index+1 < len(labels) else len(text)]
        segment = re.split(r"(?<=[.!?])\s", segment, maxsplit=1)[0]
        name = _label_key(match[0])
        values = [v for label, v in rows if _label_key(label) == name]
        if not values:
            if not _deadline_context_matches(name, segment, sources):
                return False
            continue
        closings = re.findall(r"(\d{1,2}:\d{2})\s*(?:에\s*)?(?:까지|마감|종료)", segment)
        expected = {times[-1] for value in values if (times := re.findall(r"\d{1,2}:\d{2}", value))}
        if closings and len(expected) == 1 and any(t not in expected for t in closings):
            return False
        claimed, ends = _dates(segment), {dates[-1] for v in values if (dates := _dates(v))}
        if len(claimed) >= 2 and ends and claimed[-1] not in ends:
            return False
    return True
