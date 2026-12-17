"""Read one department's quota from tables whose columns were checked by hand.

Most guides print the department's whole enrollment next to the number admitted
in this round, so the first number in a row is not the answer. Each registered
document therefore declares what every column means. Undeclared documents,
merged rows and rows that fail their own total are left unanswered.
"""
import csv
import json
import re
from difflib import get_close_matches
from pathlib import Path

from llm.evidence import _compact

_SUSI_HANYANG = {4: "학생부교과(추천형)", 5: "학생부종합(추천형)", 6: "학생부종합(서류형)", 7: "학생부종합(면접형)",
                 8: "학생부종합(고른기회)", 9: "학생부종합(사회통합)", 10: "학생부종합(특성화고졸재직자)", 11: "논술", 12: "실기/실적"}
# pages, name column, {column: label}, column holding the sum of the labelled columns
SCHEMAS = {
    "university/hanyang/2027/jungsi_text.txt": ((9, 10), 2, {
        4: "가군 수능", 5: "가군 실기/실적", 6: "나군 수능", 7: "나군 수능(정원 외)", 8: "다군 수능"}, None),
    "university/hanyang/2027/susi_text.txt": ((10, 11), 2, _SUSI_HANYANG, 13),
    "university/korea/2027/jungsi_text.txt": ((4, 5), 2, {4: "가군 일반전형", 5: "가군 교과우수전형"}, None),
    "university/korea/2027/susi_text.txt": ((4, 5), 2, {
        4: "학생부교과(학교추천전형)", 5: "학생부종합(학업우수전형)", 6: "학생부종합(계열적합전형)",
        7: "학생부종합(고른기회전형)", 8: "학생부종합(다문화전형)", 10: "학생부종합(사이버국방전형)",
        11: "논술전형", 12: "특기자전형"}, 3),
    "university/yonsei/2027/jungsi_text.txt": ((12, 13), 1, {5: "가군 일반전형", 6: "나군 일반전형"}, None),
    "university/yonsei/2027/susi_text.txt": ((11, 12), 1, {
        4: "학생부교과(추천형)", 5: "학생부종합(활동우수형)", 6: "학생부종합(국제형·국내고)",
        7: "학생부종합(국제형·해외고/검정고시)", 8: "학생부종합(국제인재)", 9: "학생부종합(기회균형)",
        10: "논술전형", 11: "특기자전형(체육인재)"}, None),
    "university/konkuk/2027/jungsi_text.txt": ((17, 18, 19), 1, {
        3: "가군 KU일반학생", 4: "나군 KU일반학생", 5: "다군 KU일반학생",
        6: "가군 기초생활및차상위(정원 외)", 7: "나군 기초생활및차상위(정원 외)", 8: "다군 기초생활및차상위(정원 외)",
        9: "가군 농어촌학생(정원 외)", 10: "나군 농어촌학생(정원 외)", 11: "다군 농어촌학생(정원 외)"}, None),
    "university/konkuk/2027/susi_text.txt": ((19, 20, 21), 1, {
        4: "학생부교과(KU지역균형)", 5: "학생부종합(KU자기추천)", 6: "학생부종합(기회균형)",
        # Column 8 (특수교육대상자) is one cell shared by a college, outside the row total.
        7: "학생부종합(특성화고교졸업자)", 9: "논술(KU논술우수자)",
        10: "실기/실적(연기우수자)", 11: "실기/실적(연출우수자)", 12: "실기/실적(체육특기자)",
        13: "학생부종합(특성화고졸재직자)"}, 3),
    "university/skku/2027/jungsi_text.txt": ((9,), 0, {1: "가군 일반전형", 2: "나군 일반전형", 3: "다군 일반전형"}, None),
    "university/skku/2027/susi_text.txt": ((9,), 0, {
        1: "학생부종합(융합인재)", 2: "학생부종합(탐구인재)", 3: "학생부종합(기회균형)", 4: "학생부종합(성균인재)",
        5: "학생부종합(성균인재-지역인재)", 6: "학생부종합(과학인재)", 7: "학생부교과(추천인재)", 8: "논술(언어형)",
        9: "논술(수리형)", 10: "실기/실적(예체능특기자)", 11: "실기/실적(예체능실기우수자)",
        13: "학생부종합(특성화고졸재직자, 정원 외)"}, None),
    "university/sogang/2027/jungsi_text.txt": ((10,), 0, {2: "나군 수능(일반)", 3: "다군 수능(일반)"}, None),
    "university/sogang/2027/susi_text.txt": ((16,), 0, {
        2: "학생부교과(지역균형)", 3: "학생부종합(일반I)", 4: "학생부종합(일반II)", 5: "학생부종합(기회균형)",
        6: "학생부종합(서강가치)", 7: "논술(일반)"}, None),
}
SCHEMAS.update({
    "university/hanyang/jungsi_text.txt": ((9, 10), 2, {
        4: "가군 수능", 5: "가군 실기/실적", 6: "가군 농어촌학생(정원 외)", 7: "가군 기회균형선발(정원 외)",
        8: "가군 특성화고교졸업자(정원 외)", 10: "나군 수능", 11: "나군 수능(정원 외)", 12: "나군 농어촌학생(정원 외)",
        13: "나군 기회균형선발(정원 외)", 14: "나군 특성화고교졸업자(정원 외)"}, None),
    "university/hanyang/susi_text.txt": ((6, 7), 2, {
        4: "학생부교과(추천형)", 5: "학생부종합(추천형)", 6: "학생부종합(서류형)", 7: "학생부종합(면접형)",
        8: "학생부종합(고른기회)", 9: "학생부종합(특성화고졸재직자)", 10: "논술", 11: "실기/실적"}, 12),
    "university/korea/jungsi_text.txt": ((4, 5), 2, {5: "가군 일반전형", 6: "가군 교과우수전형"}, None),
    "university/korea/susi_text.txt": ((4, 5, 6), (2, 1), SCHEMAS["university/korea/2027/susi_text.txt"][2], 3),
    "university/yonsei/jungsi_text.txt": ((12, 13), 1, {5: "가군 일반전형", 6: "나군 일반전형"}, None),
    "university/yonsei/susi_text.txt": ((10, 11), 1, {
        4: "학생부교과(추천형)", 5: "학생부종합(활동우수형)", 6: "학생부종합(국제형)", 7: "학생부종합(기회균형)",
        8: "논술전형", 9: "특기자전형"}, None),
    "university/konkuk/jungsi_text.txt": ((10, 11, 12), 1, SCHEMAS["university/konkuk/2027/jungsi_text.txt"][2], None),
    "university/konkuk/susi_text.txt": ((15, 16, 17), 1, {
        4: "학생부교과(KU지역균형)", 5: "학생부종합(KU자기추천)", 6: "학생부종합(기회균형)",
        7: "학생부종합(특성화고교졸업자)", 9: "논술(KU논술우수자)", 10: "실기/실적(KU연기우수자)",
        11: "실기/실적(KU체육특기자)", 12: "학생부종합(특성화고졸재직자)"}, 3),
    "university/skku/jungsi_text.txt": ((9,), 0, {1: "가군 일반전형", 2: "나군 일반전형", 3: "다군 일반전형"}, None),
    "university/skku/susi_text.txt": ((9,), (1, 0), {
        2: "학생부종합(융합형)", 3: "학생부종합(탐구형)", 4: "학생부종합(기회균형)", 5: "학생부종합(성균인재)",
        6: "학생부종합(과학인재)", 7: "학생부교과(학교장추천)", 8: "논술(언어형)", 9: "논술(수리형)",
        10: "실기/실적(예체능특기자)", 11: "실기/실적(예체능실기우수자)"}, 12),
    "university/sogang/jungsi_text.txt": ((8,), 0, {2: "나군 수능(일반)", 3: "다군 수능(일반)"}, None),
    "university/sogang/susi_text.txt": ((16,), 0, {
        2: "학생부교과(지역균형)", 3: "학생부종합(일반)", 4: "학생부종합(기회균형)", 5: "학생부종합(서강가치)",
        6: "논술(일반)"}, None),
})
# These guides have no usable extracted table (image-only or split cells). The files were transcribed from
# the page images; tests compare every column with the printed totals.
TRANSCRIBED = {"university/sogang/jungsi_text.txt", "university/sogang/susi_text.txt", "university/skku/2027/susi_text.txt", "university/sogang/2027/jungsi_text.txt", "university/sogang/2027/susi_text.txt"}
# Rows whose cells the PDF merges with a header or a neighbour, copied from the
# page image and locked to the page text they were read from.
MERGED_ROWS = Path(__file__).resolve().parents[1] / "config" / "merged_quota_rows.json"
CARRY_OVER = "수시에서 다 뽑지 못한 인원이 넘어오면 정시 모집인원은 달라질 수 있어요."


def _name(text):
    return re.sub(r"\([^)]*\)|[*†◇★☆]|[–—].*$|[·․‧･∙]", "", _compact(text))


def _label(text):
    return re.sub(r"[*†◇★☆]+", "", " ".join(text.split())).strip()


def _number(cell):
    """Admission count; a bracketed count is outside the enrollment cap."""
    # A dash from the neighbouring row can share the cell; two numbers cannot.
    cell = " ".join(part for part in cell.split() if part.strip("-"))
    return int(re.sub(r"\D", "", cell)) if re.fullmatch(r"\d[\d,]*|\(\d[\d,]*\)", cell) else None


def _row_name(row, columns):
    """First filled name cell, without a 계열 that slipped into it."""
    cell = next((row[i] for i in ((columns,) if isinstance(columns, int) else columns) if row[i].strip()), "")
    return re.sub(r"^(?:인문|자연|예능|체능)\s+", "", cell.strip())


# The same department under the name another university uses.
_OTHER_NAMES = {"의예과": ("의과대학", "의학과"), "영어영문학과": ("영문학부",), "기계공학과": ("기계공학부",)}


def _matching(rows, name_of, major):
    found = _matching_name(rows, name_of, major)
    for name in _OTHER_NAMES.get(_name(major), ()):
        found = found or _matching_name(rows, name_of, name)
    return found


def _matching_name(rows, name_of, major):
    wanted = _name(major)
    exact = [row for row in rows if _name(name_of(row)) == wanted]
    if exact:
        return exact
    # Departments switch between 학과, 학부 and 대학 from year to year.
    stem = re.sub(r"(?:학과|학부|대학)$", "", wanted)
    if stem == wanted:
        return []
    return [row for row in rows if re.sub(r"(?:학과|학부|대학)$", "", _name(name_of(row))) == stem]


def merged_rows(key, root, index=MERGED_ROWS):
    """[(page, name, {label: count})] for pages that are still the checked ones."""
    from generate_answers import load_page_text
    from llm.reviewed_facts import source_digest
    try:
        entries = json.loads(index.read_text(encoding="utf-8"))["pages"]
    except (OSError, ValueError, KeyError):
        return []
    return [(e["page"], name, counts) for e in entries if e["document"] == key
            and source_digest(load_page_text(str(root / key), e["page"])) == e["sha256"]
            for name, counts in e["rows"].items()]


def _facts(counts, tracks, labels):
    """Readable counts, or None when the named track is not one of the columns."""
    def wanted(label):
        return not tracks or any(_compact(t).removesuffix("전형") in _compact(label) for t in tracks)
    if not any(wanted(label) for label in labels):
        return None
    facts = [f"{label} {count}명" for label, count in counts.items() if count and wanted(label)]
    if not facts:
        return [f"{'·'.join(tracks)} 모집인원이 없어요" if tracks and any(counts.values()) else "모집인원이 없어요"]
    if not tracks and len(facts) > 1 and not any("정원 외" in fact for fact in facts):
        facts.insert(0, f"모두 {sum(c or 0 for c in counts.values())}명")
    return facts


# Seoul National University prints plain rows that end in their own total.
PLAIN_ROWS = {f"university/seoul/{year}{name}_text.txt": pages for year in ("", "2027/")
              for name, pages in (("susi", (9, 10, 11)), ("jungsi", (13, 14, 15)))}
_COLLEGE_UNITS = {"경영학과": "경영대학", "간호학과": "간호대학", "약학과": "약학계열"}


def _plain_row_quota(path, key, majors, tracks):
    from generate_answers import load_page_text
    from llm.table_evidence import quota_answer, simple_quota_rows
    texts = {page: load_page_text(str(path), page) for page in PLAIN_ROWS[key]}
    found, cited = [], []
    for major in majors:
        for name in filter(None, (major, _COLLEGE_UNITS.get(major))):
            pages = quota_answer(texts, [name])[1]
            if pages:
                break
        else:
            return [], []
        facts = simple_quota_rows(texts[pages[0]], [name])[name]
        if tracks:
            facts = [f for f in facts if any(_compact(t).removesuffix("전형") in _compact(f) for t in tracks)]
            if not facts:
                return [], []
        found.append((name, facts))
        cited += pages
    return found, sorted(set(cited))


def department_quota(doc_path, majors, tracks=(), root=None):
    """([(department, facts)], pages), or ([], []) unless every major is readable."""
    from generate_answers import load_page_text
    from llm.reviewed_facts import ROOT
    root = (root or ROOT).resolve()
    path = Path(doc_path).resolve()
    try:
        key = path.relative_to(root).as_posix()
    except ValueError:
        return [], []
    if majors and key in PLAIN_ROWS:
        return _plain_row_quota(path, key, majors, tracks)
    if key not in SCHEMAS or not majors:
        return [], []
    pages, name_column, columns, total_column = SCHEMAS[key]
    transcribed = key in TRANSCRIBED
    first_value = (name_column if isinstance(name_column, int) else max(name_column)) + 1
    table = path.with_name(path.name.replace("_text.txt", "_quota_transcribed.csv" if transcribed else "_tables.csv"))
    try:
        with table.open(encoding="utf-8-sig", newline="") as stream:
            records = [(int(r["Page"]), [v or "" for k, v in r.items() if k not in ("Page", None)])
                       for r in csv.DictReader(stream) if r["Page"].isdigit() and int(r["Page"]) in pages]
    except (OSError, KeyError, csv.Error):
        return [], []
    # Header and footnote rows carry text where the counts belong.
    records = [(p, row) for p, row in records if len(row) > max(columns) and _name(_row_name(row, name_column))
               and not re.search(r"학과|학부|전공|대학|모집|수능|\d명", "".join(row[first_value:]))]
    merged = merged_rows(key, root)
    texts = {page: _compact(load_page_text(str(path), page)) for page in pages}
    found, cited = [], []
    for major in majors:
        checked = _matching(merged, lambda row: row[1], major)
        if checked:
            units = [(page, name, counts) for page, name, counts in checked]
        else:
            units = []
            for page, row in _matching(records, lambda r: _row_name(r[1], name_column), major):
                # The cells must appear as one run in the page text as well.
                # A cell shared by two rows ("◉ / -") is printed elsewhere, so compare up to it.
                cells = row[first_value:]
                shared = next((i for i, c in enumerate(cells) if len(c.split()) > 1), len(cells))
                run = _compact(_row_name(row, name_column)) + "".join(_compact(c) for c in cells[:shared])
                if not transcribed and run not in texts[page]:
                    return [], []
                counts = {}
                for i, label in columns.items():
                    if _number(row[i]) is None and re.sub(r"[-·\s]", "", row[i]):
                        return [], []
                    outside = row[i].strip().startswith("(") and "정원 외" not in label
                    counts[label + ("(정원 외)" if outside else "")] = _number(row[i])
                if total_column is not None and sum(v or 0 for v in counts.values()) != (_number(row[total_column]) or 0):
                    return [], []
                units.append((page, _label(_row_name(row, name_column)), counts))
        if not units or len({name for _, name, _ in units}) != len(units):
            return [], []
        for page, name, counts in units:
            facts = _facts(counts, tracks, [*columns.values(), *counts])
            if facts is None:
                return [], []
            found.append((name, facts))
            cited.append(page)
    return found, sorted(set(cited))


# Departments admitted through a larger unit, as printed in each guide's unit table.
_SKKU_UNITS = {
    "인문과학계열": "유학·동양학과 국어국문학과 영어영문학과 프랑스어문학과 중어중문학과 독어독문학과 러시아어문학과 한문학과 사학과 철학과 문헌정보학과",
    "사회과학계열": "행정학과 정치외교학과 미디어커뮤니케이션학과 사회학과 사회복지학과 심리학과 소비자학과 아동·청소년학과 경제학과 통계학과",
    "자연과학계열": "생명과학과 수학과 물리학과 화학과 식품생명공학과 바이오메카트로닉스학과 융합생명공학과",
    "공학계열": "화학공학부 신소재공학부 기계공학부 건설환경공학부 시스템경영공학과 나노공학과"}
_SOGANG_UNITS = {
    "인문학부": "국어국문학과 사학과 철학과 종교학과", "사회과학부": "사회학과 정치외교학과 심리학과",
    "지식융합미디어학부": "신문방송학과 미디어&엔터테인먼트학과 아트&테크놀로지학과"}
PARENT_UNITS = {f"university/{slug}/{year}{name}_text.txt": units for slug, units in (("skku", _SKKU_UNITS), ("sogang", _SOGANG_UNITS))
                for year in ("", "2027/") for name in ("susi", "jungsi")}
# Former or everyday names are only suggested, never answered as if they were the same unit.
_SUGGESTED = {"신문방송학과": "미디어커뮤니케이션학과", "언론정보학과": "미디어커뮤니케이션학과"}


def _stem(name):
    return re.sub(r"(?:학과|학부|대학)$", "", _name(name))


def _parent_unit(key, major):
    names = {_stem(n) for n in (major, *_OTHER_NAMES.get(_name(major), ()))}
    return next((unit for unit, members in PARENT_UNITS.get(key, {}).items()
                 if names & {_stem(m) for m in members.split()}), "")


def _unit_names(key, root):
    """Unit names printed in the quota table, or None when they cannot be listed."""
    from generate_answers import load_page_text
    path = root / key
    if key in PLAIN_ROWS:
        pages, cells = PLAIN_ROWS[key], []
    elif key in SCHEMAS:
        pages, name_column = SCHEMAS[key][:2]
        table = path.with_name(path.name.replace("_text.txt", "_quota_transcribed.csv" if key in TRANSCRIBED else "_tables.csv"))
        try:
            with table.open(encoding="utf-8-sig", newline="") as stream:
                cells = [_label(_row_name([v or "" for k, v in r.items() if k not in ("Page", None)], name_column))
                         for r in csv.DictReader(stream) if r["Page"].isdigit() and int(r["Page"]) in pages]
        except (OSError, KeyError, csv.Error):
            return None
    else:
        return None
    text = "\n".join(load_page_text(str(path), page) for page in pages)
    cells += [name for _, name, _ in merged_rows(key, root)] + [line.strip(" *†☆\t") for line in text.splitlines()]
    names = {c for c in cells if re.fullmatch(r"[가-힣A-Za-z·&]{2,24}(?:학과|학부|계열|대학)", c)}
    return pages, names, _compact(text) + _compact("".join(cells))


def missing_unit_note(doc_path, major, root=None):
    """(text, pages) when the quota table has no such unit, else ("", [])."""
    from llm.reviewed_facts import ROOT
    root = (root or ROOT).resolve()
    try:
        key = Path(doc_path).resolve().relative_to(root).as_posix()
    except ValueError:
        return "", []
    listed = _unit_names(key, root)
    names = [major, *_OTHER_NAMES.get(_name(major), ())]
    if not listed:
        return "", []
    pages, units, text = listed
    # "통계학과" is part of "응용통계학과", which is a different unit to suggest.
    longer = [u for u in sorted(units) if len(_stem(major)) > 1 and _stem(u) != _stem(major) and _stem(u).endswith(_stem(major))]
    for name in ["계약학과", *longer]:
        text = text.replace(_compact(name), "/")
    # A unit that is printed but unreadable is not missing.
    if any(_compact(_stem(n) if len(_stem(n)) > 1 else n) in text for n in names):
        return "", []
    suggestion = _SUGGESTED.get(_name(major), "")
    if suggestion and (suggestion in units or _parent_unit(key, suggestion)):
        similar = [suggestion]
    else:
        stems = {_stem(u): u for u in sorted(units) if not u.endswith("대학")}
        close = get_close_matches(_stem(major), stems, n=3, cutoff=0.6)
        close += [s for s in stems if len(_stem(major)) > 2 and s[:3] == _stem(major)[:3] and s not in close]
        similar = list(dict.fromkeys(longer + [stems[s] for s in close]))[:3]
    text = f"모집인원 표에 ‘{major}’라는 모집단위가 없어요."
    if similar:
        return text + f" 찾으시는 학과가 혹시 여기에 있나요? {' / '.join(similar)}", [pages[0]]
    return text + " 학과 이름이 다르거나 다른 모집단위에 포함되어 있을 수 있으니 정확한 이름을 한 번 더 확인해 주세요.", [pages[0]]


def quota_text(doc_path, majors, aliases, tracks, round_name):
    """(answer text, pages) for the named departments, or ("", [])."""
    from llm.reviewed_facts import ROOT
    try:
        key = Path(doc_path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return "", []
    found, pages = department_quota(doc_path, majors, tracks)
    parents = list(dict.fromkeys(filter(None, (_parent_unit(key, m) for m in majors))))
    if not parents:
        if not found:
            found, pages = department_quota(doc_path, aliases, tracks)
        if found:
            return render_quota(found, round_name), pages
        notes = [missing_unit_note(doc_path, m) for m in majors]
        if notes and all(text for text, _ in notes):
            return "\n".join(text for text, _ in notes), sorted({p for _, ps in notes for p in ps})
        return "", []
    own = [m for m in majors if not _parent_unit(key, m)]
    if own and not found:
        found, pages = department_quota(doc_path, own, tracks)
        if not found:
            return "", []
    units, unit_pages = department_quota(doc_path, parents, tracks)
    if not units:
        return "", []
    members = "·".join(m for m in majors if _parent_unit(key, m))
    note = (f"{members}에 바로 들어가는 전공예약 인원 외에 {'·'.join(parents)}로 입학해 2학년 때 전공을 정하는 방법도 있어요. 아래는 계열 전체 인원이에요."
            if found and not own else f"{members}: {'·'.join(parents)} 소속이에요. 아래는 {'·'.join(parents)} 전체 인원이에요.")
    if "/sogang/" in key and round_name == "수시":
        track = "일반I" if "/2027/" in key else "일반"
        note += f" 학생부종합({track})은 학과별로 나눠 뽑으니 학과별 인원은 모집요강을 확인해 주세요."
    lines = [f"{name}: {', '.join(facts)}" for name, facts in found]
    return "\n".join(lines + [note, render_quota([u for u in units if u not in found], round_name)]), sorted({*pages, *unit_pages})


def render_quota(found, round_name):
    lines = [f"{name}: {', '.join(facts)}" for name, facts in found]
    return "\n".join(lines + ([CARRY_OVER] if round_name == "정시" else []))
