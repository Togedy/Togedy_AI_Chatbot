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
        if r.get("whole_university") and (plan.majors or _NARROWER.search(plan.question.replace(" ", ""))):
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
