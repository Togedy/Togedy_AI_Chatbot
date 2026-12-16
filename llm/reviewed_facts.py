"""Source-locked structured records for manually reviewed merged tables.

The reviewed data is a small, explicit corpus index, never a list of questions
or model answers. New records require checking all stages in the original PDF.
"""
import hashlib
import json
from pathlib import Path
import re
from query_constraints import conditions, satisfies

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "config" / "reviewed_admission_facts.json"
ART_INDEX = ROOT / "config" / "reviewed_art_admissions_2027.json"


def source_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source_is_current(path, entry):
    from generate_answers import load_page_text
    source = load_page_text(str(path), entry["page"])
    compact = re.sub(r"\s+", "", source)
    return source_digest(source) == entry.get("source_sha256") and all(
        re.sub(r"\s+", "", anchor) in compact for anchor in entry["anchors"])


def _same_major(asked, major):
    # "디자인과" asks about design in general, not only a unit with that exact name.
    return (re.sub(r"(?:학과|과)$", "", asked) if asked in GENERIC_MAJORS else asked) in major


GENERIC_MAJORS = ("디자인과", "디자인학과", "미술과", "미술학과")


def verified_records(index=INDEX, root=ROOT):
    try:
        records = json.loads(Path(index).read_text(encoding="utf-8"))["facts"]
    except (OSError, ValueError, KeyError):
        return []
    valid = []
    for record in records:
        path = (root / record["document"]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            continue
        if not all(_source_is_current(path, entry) for entry in [record, *record.get("also", [])]):
            continue
        stages = record.get("stages", [])
        if not stages or any(sum(s["components"].values()) != 100 for s in stages):
            continue
        if not record["practical_required"] and any("실기" in c for s in stages for c in s["components"]):
            continue
        valid.append(record)
    return valid


def matches(record, plan):
    if record["university"] in plan.constraints.get("excluded_universities", []):
        return False
    if any(re.sub(r"\s+", "", m) in re.sub(r"\s+", "", record["major"])
           for m in plan.constraints.get("excluded_majors", [])):
        return False
    if plan.universities and record["university"] not in plan.universities:
        return False
    if plan.rounds and record["round"] not in plan.rounds:
        return False
    if plan.majors and not any(_same_major(m, record["major"]) for m in plan.majors):
        return False
    if plan.tracks and not all(t in record["track"] for t in plan.tracks):
        return False
    if plan.constraints.get("no_practical") and record["practical_required"]:
        return False
    stage = plan.constraints.get("stage")
    if stage:
        selected = [s for s in record["stages"] if s["name"] == stage]
        if len(selected) != 1:
            return False
        final = selected[0]["components"]
    else:
        final = record["stages"][-1]["components"]
    for condition in conditions(plan.constraints):
        values = [v for c, v in final.items() if condition["component"] in c]
        # Do not invent a zero percentage for an unlisted selection component.
        if not values or not satisfies(sum(values), condition):
            return False
    return True


def _line(record):
    stages = []
    for stage in record["stages"]:
        parts = " + ".join(f"{name} {value}%" for name, value in stage["components"].items())
        selection = "" if stage["selection"] == "최종 선발" else f"({stage['selection']} 선발)"
        prefix = "" if len(record["stages"]) == 1 else stage["name"] + " "
        stages.append(prefix + parts + selection)
    quota = f" {record['quota']}명" if record.get("quota") else ""
    head = f"- {record['university']} {record['round']} {record['track']} {record['major']}{quota}"
    practical = "실기 있음" if record["practical_required"] else "실기 없음"
    return f"{head}: {' → '.join(stages)} ({practical})." + (f" {record['notes']}" if record["notes"] else "")


def _source_rows(records):
    rows = {}
    for r in records:
        for page in [r["page"], *(source["page"] for source in r.get("also", []))]:
            rows.setdefault((r["university"], r["round"]), []).append(
                {"matched_uni": r["university"], "matched_type": r["round"], "doc_path": str(ROOT / r["document"]),
                 "page_index": page, "score": 1.0, "snippet": r["major"] + " " + r["track"]})
    return rows


def _no_match_answer(plan, records):
    """Say that nothing fits, but only where every art record of the year is on file."""
    if plan.majors or plan.tracks or not plan.universities or not records:
        return None
    try:
        complete = json.loads(ART_INDEX.read_text(encoding="utf-8"))["complete_universities"]
    except (OSError, ValueError, KeyError):
        return None
    if not set(plan.universities) <= set(complete):
        return None
    scope = [r for r in records if r["university"] in plan.universities and (not plan.rounds or r["round"] in plan.rounds)]
    main = [r for r in scope if not r.get("related")]
    other_round = [r for r in records if r["university"] in plan.universities and not r.get("related")] if not main else []
    related = [r for r in scope if r.get("related")] if plan.constraints.get("no_practical") else []
    names = " ".join(["·".join(plan.universities), "·".join(plan.rounds)]).strip()
    constrained = plan.constraints.get("no_practical") or conditions(plan.constraints)
    if main and not constrained:
        return None
    parts = ([f"{names} 모집요강에는 말씀하신 조건에 맞는 미술·디자인 전형이 없어요. 대신 이렇게 뽑아요."] + [_line(r) for r in main]
             if main else [f"{'·'.join(plan.universities)}는 {'·'.join(plan.rounds)}에서 미술·디자인 모집단위를 뽑지 않아요. 다른 모집에서는 이렇게 뽑아요."] + [_line(r) for r in other_round]
             if other_round else [f"{'·'.join(plan.universities)} 모집요강에는 미술대학이나 미술·디자인 실기 전형이 없어요."])
    if related:
        parts += [RELATED] + [_line(r) for r in related]
    return "\n".join(parts), _source_rows(main + other_round + related)


RELATED = "미대는 아니지만 실기 없이 지원할 수 있는 디자인 관련 학과도 있어요."


def discovery_answer(plan):
    if plan.intent != "discovery" or any(t not in ("전형방법", "모집인원") for t in plan.topics):
        return None
    from admission_year import is_selected_document
    # A reviewed record only answers for the academic year the question reads.
    available = [r for r in verified_records() + verified_records(ART_INDEX)
                 if is_selected_document(plan, ROOT / r["document"])]
    matched = [r for r in available if matches(r, plan)]
    related = [r for r in matched if r.get("related")] if plan.constraints.get("no_practical") else []
    records = [r for r in matched if not r.get("related")]
    if "모집인원" in plan.topics and not (records and all(r.get("quota") for r in records)):
        return None
    if not records or (plan.universities and not set(plan.universities) <= {r["university"] for r in records}):
        current = [r for r in available if r["document"].split("/")[2] == "2027"]
        return _no_match_answer(plan, current) if not records else None
    if plan.majors and not all(any(_same_major(m, r["major"]) for r in records) for m in plan.majors):
        return None
    opening = ("제가 가진 모집요강에서 확인한 전형이에요. 전국 전체 목록은 아니에요." if all(r.get("quota") for r in records)
               else "모집요강에서 확인해 둔 사례 일부예요. 해당 학년도의 전체 목록은 아니에요.")
    parts = [opening] + [_line(r) for r in records]
    if related:
        parts += [RELATED] + [_line(r) for r in related]
    return "\n".join(parts), _source_rows(records + related)


def art_major_answer(plan):
    """How a named art department selects, e.g. "고려대 디자인조형학부 전형방법"."""
    if (plan.intent != "fact" or "전형방법" not in plan.topics or set(plan.topics) - {"전형방법", "모집인원"}
            or len(plan.universities) != 1 or not plan.majors):
        return None
    from admission_year import is_selected_document
    records = [r for r in verified_records(ART_INDEX) if matches(r, plan) and is_selected_document(plan, ROOT / r["document"])]
    if not records or not all(any(_same_major(m, r["major"]) for r in records) for m in plan.majors):
        return None
    return "\n".join(_line(r) for r in records), _source_rows(records)
