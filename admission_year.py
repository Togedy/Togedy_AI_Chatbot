"""Fail closed on unregistered, changed or mismatched admission documents.

Several academic years can be registered for one university and round. Each
record in config/admission_documents.json names its year and its text file,
for example university/seoul/susi_text.txt (2026) next to
university/seoul/2027/susi_text.txt (2027). A question that names a year uses
that year's document; otherwise the latest registered year is used.
"""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from settings import PROJECT_ROOT, UNIVERSITY_DIR
from utils.mapping_loader import uni_to_slug, type_to_slug


CATALOG_PATH = PROJECT_ROOT / "config" / "admission_documents.json"
_YEAR = re.compile(r"(20\d{2})\s*학년도")


def catalog():
    try:
        return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["documents"]
    except (OSError, ValueError, KeyError):
        return []


def record_key(record):
    """(university slug, round slug) of a record, with or without a year folder."""
    parts = Path(record["text_path"]).parts
    stem = parts[-1].removesuffix("_text.txt")
    folders = [p for p in parts[:-1] if not re.fullmatch(r"20\d{2}", p)]
    return (record.get("university") or (folders[-1] if folders else ""),
            record.get("round") or stem)


def requested_years(question):
    return sorted({int(y) for y in _YEAR.findall(question or "")})


def requested_year(question):
    years = requested_years(question)
    return years[0] if len(years) == 1 else None


def available_years(uni_slug=None, round_slug=None, records=None):
    records = catalog() if records is None else records
    return sorted({r["academic_year"] for r in records
                   if (not uni_slug or record_key(r)[0] == uni_slug)
                   and (not round_slug or record_key(r)[1] == round_slug)})


def document_record(uni_slug, round_slug, year=None, records=None):
    """The registered record for a pair: the given year, or the latest year."""
    records = catalog() if records is None else records
    matches = [r for r in records if record_key(r) == (uni_slug, round_slug)
               and (year is None or r["academic_year"] == year)]
    return max(matches, key=lambda r: r["academic_year"], default=None)


def document_path(uni_slug, round_slug, year=None, records=None):
    """Text path for a pair and year. Unregistered pairs keep the legacy flat path
    when no year is asked, so retrieval still reports a missing document."""
    if not (uni_slug and round_slug):
        return ""
    record = document_record(uni_slug, round_slug, year, records)
    if record:
        return str(PROJECT_ROOT / record["text_path"])
    if year is None:
        return str(UNIVERSITY_DIR / uni_slug / f"{round_slug}_text.txt")
    return ""


def document_paths(uni_slug, round_slug, records=None):
    """Every registered year's text path for a pair, newest first."""
    records = catalog() if records is None else records
    matches = sorted((r for r in records if record_key(r) == (uni_slug, round_slug)),
                     key=lambda r: r["academic_year"], reverse=True)
    if matches:
        return [PROJECT_ROOT / r["text_path"] for r in matches]
    return [UNIVERSITY_DIR / uni_slug / f"{round_slug}_text.txt"]


def catalog_year(path, records=None):
    """Registered year of a document path, without checking its digest."""
    path = Path(path).resolve()
    records = catalog() if records is None else records
    for record in records:
        if (PROJECT_ROOT / record["text_path"]).resolve() == path:
            return record["academic_year"]
    return None


def is_selected_document(plan, path, records=None):
    """True when `path` is the document this plan reads for its pair: the
    requested year's document, or the latest one when no year was asked.
    Reviewed shortcuts built on another year's document must not answer."""
    records = catalog() if records is None else records
    path = Path(path).resolve()
    for record in records:
        if (PROJECT_ROOT / record["text_path"]).resolve() == path:
            chosen = document_record(*record_key(record), requested_year(plan.question), records)
            return chosen is record
    return False


@lru_cache(maxsize=64)
def _digest(path, size, modified_ns, normalize_newlines=False):
    data = Path(path).read_bytes()
    if normalize_newlines:
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def verified_year(path, records=None):
    path = Path(path).resolve()
    records = catalog() if records is None else records
    for record in records:
        if (PROJECT_ROOT / record["text_path"]).resolve() != path:
            continue
        for key in ("text", "pdf"):
            source = PROJECT_ROOT / record[f"{key}_path"]
            if not source.is_file():
                return None
            stat = source.stat()
            if _digest(str(source), stat.st_size, stat.st_mtime_ns, key == "text") != record[f"{key}_sha256"]:
                return None
        return record["academic_year"]
    return None


def year_clarification(plan):
    """Check before reviewed shortcuts as well as ordinary retrieval."""
    if not (plan.topics or plan.intent == "discovery") or plan.intent in ("external_data", "campus"):
        return None
    years = requested_years(plan.question)
    if re.search(r"올해|내년|금년|최신|최근|작년|지난해|전년도|20\d{2}\s*년", plan.question) and not years:
        return "자료의 학년도를 정확히 맞추기 위해 확인할게요. 몇 학년도 모집요강이 궁금하신가요? 예: 2027학년도"
    if len(years) > 1:
        return "학년도별로 자료를 구분해 확인해야 해요. 한 번에 하나의 학년도를 지정해 주세요."
    records = catalog()
    if not records:
        return "모집요강의 학년도 등록 정보를 확인할 수 없어요. 자료 등록 정보를 점검해야 해요."
    unis = {uni_to_slug(u) for u in plan.universities}
    rounds = {type_to_slug(t) for t in plan.rounds}
    selected = [r for r in records if (not unis or record_key(r)[0] in unis)
                and (not rounds or record_key(r)[1] in rounds)]
    requested = years[0] if years else None
    pairs = sorted({record_key(r) for r in selected})
    chosen = [document_record(u, t, requested, selected) for u, t in pairs]
    if requested is not None and (not selected or (plan.universities and plan.rounds and None in chosen)
                                  or all(c is None for c in chosen)):
        available = sorted({r["academic_year"] for r in selected})
        label = ", ".join(f"{y}학년도" for y in available) or "등록된 학년도 없음"
        return f"요청하신 {requested}학년도와 일치하는 검증된 모집요강을 확보하지 못했어요. 보유 자료: {label}. 확인할 학년도를 다시 알려주세요."
    chosen = [c for c in chosen if c]
    if any(verified_year(PROJECT_ROOT / r["text_path"], records) != r["academic_year"] for r in chosen):
        return "보유 모집요강이 등록된 자료와 달라 학년도를 검증할 수 없어요. 원문과 학년도 정보를 다시 검토해야 해요."
    return None


def source_year_notice(pairs):
    records = catalog()
    paths = {row["doc_path"] for rows in pairs.values() for row in rows if row.get("doc_path")}
    years = {verified_year(p, records) for p in paths}
    if paths and None not in years:
        return "자료 기준: " + ", ".join(f"{y}학년도 모집요강" for y in sorted(years))
    return ""
