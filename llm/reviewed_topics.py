"""Topic lookup over reviewed, source-locked tables, with explicit scope.

These records are maintained admissions data, not query/answer fixtures. A
record is unusable until every referenced source page has a matching digest.
"""
import json
import re
from pathlib import Path

from llm.reviewed_facts import ROOT, source_digest

INDEX = ROOT / "config/reviewed_topic_tables.json"


def load_topics(index=INDEX, root=ROOT):
    from generate_answers import load_page_text
    try:
        records = json.loads(Path(index).read_text(encoding="utf-8"))["records"]
    except (OSError, ValueError, KeyError):
        return []
    result = []
    for record in records:
        valid = bool(record.get("sources")) and bool(record.get("rows"))
        for source in record.get("sources", []):
            path = (root / source["document"]).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                valid = False
                break
            text = load_page_text(str(path), source["page"])
            if not text or source_digest(text) != source.get("sha256"):
                valid = False
                break
        if valid:
            result.append(record)
    return result


# A whole-university total does not answer a question about part of it.
_NARROWER = re.compile(
    r"학과|학부|전공|계열|대학원|[가나다]군|정원외|농어촌|기회균형|고른기회|특별전형|특성화고|"
    r"경영|경제|의대|의예|치대|치의|약대|약학|수의|간호|컴퓨터|컴공|소프트웨어|전자|전기|기계|화학|화공|생명|반도체|"
    r"인공지능|ai|심리|사회|정치|행정|국문|영문|국어|영어|수학|물리|사학|철학|교육|사범|체육|음대|미대|무용|연극|영화|"
    r"건축|통계|공대|자전|문과|이과|인문|자연", re.I)


def select_topic(records, plan, university, round_name, topic):
    from admission_year import is_selected_document
    matches = []
    asked = plan.question.replace(" ", "")
    for major in plan.majors:  # "국어국문학과" is not a question about the 국어 section.
        asked = asked.replace(major, "")
    for r in records:
        if (r["university"], r["round"], r["topic"]) != (university, round_name, topic):
            continue
        if any(term in asked for term in r.get("excluded_terms", [])):
            continue
        if not all(is_selected_document(plan, ROOT / s["document"]) for s in r["sources"]):
            continue
        narrow = plan.question.replace(" ", "")
        if any("군" in value for _, value in r["rows"]):
            narrow = re.sub(r"[가나다]군", "", narrow)  # These rows already split by 가·나·다군.
        if r.get("whole_university") and (plan.majors or _NARROWER.search(narrow)):
            continue
        if plan.constraints.get("art") and topic == "전형방법":
            # The overview does not say which art departments skip practical tests.
            continue
        if plan.tracks and (not r.get("tracks") or not all(t in r["tracks"] for t in plan.tracks)):
            continue
        if plan.majors and topic in ("전형방법", "서류평가", "수능최저") and not r.get("covers_every_unit"):
            if not all(m in r.get("majors", []) for m in plan.majors):
                continue
        matches.append(r)
    if len(matches) != 1:
        return None
    return matches[0]


def render_topic(record):
    lines = [record["scope"]]
    lines.extend(f"- {label}: {value}" for label, value in record["rows"])
    if record.get("notes"):
        lines.append(record["notes"])
    return "\n".join(lines)


_SPECIAL_ROWS = {"영어": ("영어",), "한국사": ("한국사",), "가산점": ("가산",)}


def scope_sections(record, question):
    """Keep the CSAT rows the question asks about: English, Korean history, bonus points, or the weights."""
    asked = re.sub(r"\s+", "", question)
    asked = re.sub(r"국어국문|국어교육|수학과|수학교육|대학수학능력", "", asked)
    wanted = {kind for kind, terms in _SPECIAL_ROWS.items() if any(t in asked for t in terms)}
    weights = re.search(r"국어|수학|탐구|사탐|과탐|비율|영역별|퍼센트|%", asked)
    if not wanted:
        return record
    rows = [row for row in record["rows"]
            if any(row[0].startswith(kind) for kind in wanted)
            or weights and not any(row[0].startswith(kind) for kind in _SPECIAL_ROWS)]
    return {**record, "rows": rows or record["rows"], "notes": record.get("notes") if weights else None}


# Rows for these units use their own method; a row that also names a general
# group ("인문·자연계열", "전 모집단위") still applies to everyone else.
_SPECIAL_UNITS = re.compile(r"음악|성악|피아노|작곡|관현악|미술|디자인|체육|스포츠|체능|예능|연극|영화|무용"
                            r"|의예|의과|의학|치의|수의|약학|사이버국방|언더우드|국제|사범")
_GENERAL_GROUP = re.compile(r"인문|자연|일반계열|상경|공학|공과|전 모집단위|통합")
_SHARED_ROWS = ("영어", "한국사", "가산")


def scope_major(record, majors):
    """Keep the rows that apply to the asked department instead of every college's method."""
    stems = [re.sub(r"(?:학과|학부|과)$", "", m) for m in majors]
    shared = [row for row in record["rows"] if row[0].startswith(_SHARED_ROWS)]
    units = [row for row in record["rows"] if row not in shared]
    # "일반계열(의예과 제외)" does not name 의예과 as its own unit.
    named = [row for row in units if any(stem and stem in re.sub(r"\([^)]*제외\)", "", row[0]) for stem in stems)]
    scope = record["scope"]
    if named:
        note = "다른 학과는 방법이 달라 이 학과에 해당하는 내용만 안내했어요."
        if record["topic"] == "전형방법" and not any(stem in scope for stem in stems):
            # The overview sentence describes the general units, not this one.
            scope = f"{record['university']} {record['round']} {'·'.join(majors)} 선발 방법이에요."
    else:
        if any(_SPECIAL_UNITS.search(m) for m in majors):
            return record
        named = [row for row in units if not _SPECIAL_UNITS.search(row[0]) or _GENERAL_GROUP.search(row[0])]
        note = "의예과·예체능처럼 방법이 다른 학과는 빼고 안내했어요."
    if not named or len(named) == len(units):
        return record
    return {**record, "scope": scope, "rows": named + shared,
            "notes": " ".join(x for x in (record.get("notes"), note) if x)}


def scope_tracks(record, tracks):
    """Keep the rows of the named track when the record separates them."""
    labels = [row for t in tracks for row in record.get("track_rows", {}).get(t, [])]
    if not labels:
        return record
    scope = next((record["track_openings"][t] for t in tracks if t in record.get("track_openings", {})), record["scope"])
    return {**record, "rows": [row for row in record["rows"] if row[0] in labels], "scope": scope}


def scope_applicant(record, applicant):
    labels = record.get("applicant_rows", {}).get(applicant)
    if not labels:
        return None
    rows = [row for row in record["rows"] if row[0] in labels]
    if len(rows) != len(labels):
        return None
    scope = record.get("applicant_openings", {}).get(applicant, f"{applicant} 지원자 제출서류예요.")
    return {**record, "rows": rows, "scope": scope}


def source_rows(record):
    return [{"matched_uni": record["university"], "matched_type": record["round"],
             "doc_path": str(ROOT / s["document"]), "page_index": s["page"],
             "score": 1.0, "snippet": record["scope"]} for s in record["sources"]]
