"""One interpretation of a question, shared by retrieval and generation."""
from dataclasses import dataclass, field
import re
from query_constraints import parse_percentages, invalid_conditions


UNIVERSITIES = {
    "단국대": ("단국대학교", "단국대"),
    "건국대": ("건국대학교", "건국대", "건대"),
    "서울대": ("서울대학교", "서울대"),
    "연세대": ("연세대학교", "연세대", "연대"),
    "고려대": ("고려대학교", "고려대", "고대"),
    "서강대": ("서강대학교", "서강대"),
    "성균관대": ("성균관대학교", "성균관대", "성대"),
    "한양대": ("한양대학교", "한양대"),
}
TOPICS = {
    "모집인원": ("모집인원", "선발인원", "몇명", "뽑", "정원", "군"),
    "전형일정": ("일정", "원서접수", "합격자발표", "등록기간", "언제", "원서내", "원서넣",
             "원서마감", "접수기간", "접수마감"),
    "제출서류": ("제출서류", "필요서류", "구비서류", "서류도", "서류는"),
    "전형방법": ("전형방법", "평가방법", "평가방식", "반영비율", "들어가는방법", "전형안내",
             "면접", "반영", "퍼센트", "%", "비율", "어떻게뽑", "어떻게선발", "선발방법", "전형요소",
             "교과평가", "실기"),
    "지원자격": ("지원자격", "자격요건", "지원가능", "지원할수있", "지원돼", "지원되", "지원해도"),
    "수능최저": ("최저",),
    "영어등급": ("영어등급", "영어환산", "등급환산", "영어반영", "영어점수"),
    # Section weights, English and Korean-history grades, and bonus points.
    "수능반영": ("국어", "수학", "탐구", "사탐", "과탐", "한국사", "가산", "감점", "영역별", "수능반영", "수능비율"),
    "서류평가": ("서류평가", "물리", "기타과목", "과목중요", "이수", "불이익"),
}


# Spaces are removed before matching, so "일정 원서접수" becomes "일정원서접수"
# and contains "정원". Such variants need a boundary check.
_TOPIC_PATTERNS = {
    "정원": re.compile(r"(?<!일)정원(?!서)"),
    # "어떻게 뽑아요" asks how students are selected, not how many.
    "뽑": re.compile(r"(?<!어떻게)뽑"),
    # "면접 언제" is a schedule question; "면접 있어요" asks about the method.
    "면접": re.compile(r"면접(?!일|날|언제|일정|시간)"),
    # English reflection belongs to the English-grade topic.
    "반영": re.compile(r"(?<!영어)반영"),
    # "가군 나군", "몇 군이야" ask for the admission group; "군면접" is an interview.
    "군": re.compile(r"(?:몇|[가나다])군(?!면접)|군(?:은|이야|이에요|인가|별)"),
    "영어점수": re.compile(r"영어.{0,4}(?:등급|감점|점수)"),
    # Majors and the CSAT's name are not section questions.
    # A section name alone ("배터리 탐구를 했어요") is not about CSAT weights.
    "국어": re.compile(r"국어(?!국문|교육|과).{0,4}(?:반영|비율|가산|%|퍼센트|표준|백분위|배점|비중)"),
    "수학": re.compile(r"(?<!대학)수학(?!과|교육|능력|통계).{0,4}(?:반영|비율|가산|%|퍼센트|표준|백분위|배점|비중)"),
    "탐구": re.compile(r"탐구(?!인재).{0,4}(?:반영|비율|가산|%|퍼센트|표준|백분위|배점|비중|변환|과목수)"),
    "수능반영": re.compile(r"수능.{0,3}(?:반영|비율)"),
}

_AFTER_MAJOR = r"(?=과|모집|몇|정시|수시|정원|인원|얼마|은|는|$)"
_SHORT_MAJORS = [
    (r"경영대학", "경영학과"), (r"국문과", "국어국문학과"), (r"영문과", "영어영문학과"), (r"중문과", "중어중문학과"),
    (r"독문과", "독어독문학과"), (r"불문과", "불어불문학과"), (r"노문과", "노어노문학과"),
    (r"정외과", "정치외교학과"), (r"수교과", "수학교육과"), (r"영교과", "영어교육과"), (r"국교과", "국어교육과"),
    (r"(?:의대|의예)" + _AFTER_MAJOR, "의예과"), (r"치대|치의예", "치의예과"), (r"수의대|수의예", "수의예과"),
    (r"약대", "약학과"), (r"간호" + _AFTER_MAJOR, "간호학과"),
    *((name + _AFTER_MAJOR, name + suffix) for name, suffix in (
        ("경영", "학과"), ("경제", "학과"), ("심리", "학과"), ("행정", "학과"), ("통계", "학과"), ("기계", "공학과"))),
]
TRACK_ALIASES = {"학종": "학생부종합", "교과전형": "학생부교과", "학업우수": "학업우수전형", "계열적합": "계열적합전형",
                 "학교추천": "학교추천전형"}

# Universities without a registered admissions guide. They are named so the
# chatbot can say so instead of asking which university the user means.
UNSUPPORTED_UNIVERSITIES = (
    "카이스트", "KAIST", "포스텍", "POSTECH", "포항공대", "지스트", "GIST", "유니스트", "UNIST",
    "디지스트", "DGIST", "이화여대", "중앙대", "경희대", "한국외대", "서울시립대", "시립대",
    "홍익대", "홍대", "한예종", "한국예술종합학교", "서울예대", "동국대", "숙명여대", "국민대", "숭실대", "세종대", "광운대", "명지대", "인하대",
    "아주대", "부산대", "경북대", "전남대", "충남대", "중앙대학교",
)
_OTHER_UNIVERSITY = re.compile(r"([가-힣]{2,6})대학교")

_MOTIVATION = ("공부하기싫", "공부싫", "공부가싫", "하기싫어", "의욕이없", "의욕없", "슬럼프",
               "집중이안", "공부가안", "공부안돼", "공부를안하")
_FEASIBILITY = ("갈수있", "합격할수있", "붙을수있", "합격가능", "합격할까", "갈수있을까", "가능성")


def _mentions(text, variant):
    pattern = _TOPIC_PATTERNS.get(variant)
    return bool(pattern.search(text)) if pattern else variant in text


TRACKS = (
    "논술", "학생부종합", "학생부교과", "KU일반학생", "KU자기추천",
    "지역균형", "일반전형", "고른기회전형", "학교추천전형",
    "학업우수전형", "계열적합전형", "미술특기자",
)


def compact(text):
    return re.sub(r"\s+", "", text or "")


def normalize_question_text(question):
    """Remove retry-form label help before both NER and rule interpretation."""
    return re.sub(
        r"(?m)^(\s*(?:대학|전형|학과·모집단위|희망 학과·전공|궁금한 내용))\([^\n]*?\)(?=\s*[:：])",
        r"\1", question,
    )


def values(ner, key):
    value = (ner or {}).get(key, (ner or {}).get({"UNI": "uni", "TYPE": "type", "KEYWORD": "keywords"}[key], []))
    return list(dict.fromkeys(str(x).strip() for x in (value if isinstance(value, list) else [value]) if x))


@dataclass
class QuestionPlan:
    question: str
    universities: list = field(default_factory=list)
    rounds: list = field(default_factory=list)
    topics: list = field(default_factory=list)
    majors: list = field(default_factory=list)
    keywords: list = field(default_factory=list)
    tracks: list = field(default_factory=list)
    intent: str = "fact"
    advice: str = ""
    constraints: dict = field(default_factory=dict)
    conversation_context: object = None

    def ner(self):
        return {"UNI": self.universities, "TYPE": self.rounds, "KEYWORD": self.keywords}


def build_question_plan(question, ner=None):
    # The retry form's examples are label help, not selected values. Leaving
    # '전형(수시·정시):' blank must not count as requesting both rounds.
    question = normalize_question_text(question)
    text = compact(question)
    plan = QuestionPlan(question)
    explicit = [u for u, names in UNIVERSITIES.items() if any(name in text for name in names)]
    if "서연고" in text:
        explicit += ["서울대", "연세대", "고려대"]
    elif "연고대" in text:
        explicit += ["연세대", "고려대"]
    excluded_unis = [u for u, names in UNIVERSITIES.items() if any(
        re.search(re.escape(name) + r"(?:은|는|을|를)?(?:제외|말고|빼고)", text) for name in names)]
    if excluded_unis:
        plan.constraints["excluded_universities"] = excluded_unis
    plan.universities = [u for u in dict.fromkeys(explicit or values(ner, "UNI")) if u not in excluded_unis]
    plan.rounds = [r for r in ("수시", "정시") if r in text] or values(ner, "TYPE")
    plan.tracks = [t for t in TRACKS if t.lower() in text.lower()]
    plan.tracks += [t for a, t in TRACK_ALIASES.items() if a in text and t not in plan.tracks]
    if "ku일반학생" in text.lower():
        plan.universities = plan.universities or ["건국대"]
        plan.rounds = plan.rounds or ["정시"]
    if not plan.rounds and any(t in plan.tracks for t in ("논술", "학생부종합", "학생부교과", "KU자기추천", "학교추천전형", "학업우수전형", "계열적합전형", "미술특기자")):
        plan.rounds = ["수시"]
    plan.topics = [topic for topic, variants in TOPICS.items() if any(_mentions(text, v) for v in variants)]
    if (plan.rounds == ["정시"] and "전형방법" in plan.topics and "수능반영" not in plan.topics
            and re.search(r"반영비율|비율|비중", text) and not re.search(r"실기|미대|미술|디자인|예체능|체육|음대", text)):
        plan.topics.append("수능반영")  # In 정시, "반영비율" usually means the CSAT section weights too.
    if "수능반영" in plan.topics:
        # "수능 반영비율" and "수학 반영비율 높아?" ask for section weights, not the track's makeup.
        if not any(_mentions(text, v) for v in ("전형방법", "평가방법", "면접", "선발방법", "전형요소", "실기", "교과평가", "%")):
            plan.topics = [t for t in plan.topics if t != "전형방법"]
        sections = ("국어", "수학", "탐구", "사탐", "과탐", "한국사", "영역별", "수능반영", "수능비율")
        if "영어등급" in plan.topics and not any(_mentions(text, v) for v in sections):
            plan.topics.remove("수능반영")  # "영어 몇 등급이면 감점" is about English alone.
    if not plan.topics:
        plan.topics = [k for k in values(ner, "KEYWORD") if k in TOPICS]
    if "수능최저" in plan.topics and not plan.rounds:
        plan.rounds = ["수시"]  # These minimums belong to the early round.
    if not plan.topics and (re.search(r"전형(?:을|은|에대해)?(?:알려|설명|어때|어떻)", text)
                            or plan.tracks and re.search(r"전형(?:은|이|$)|뭐야|뭐예요|뭔가요|설명", text)):
        # "논술 전형 알려줘" asks how that track selects students; "KU일반학생은?"
        # keeps the topic of the previous turn.
        plan.topics = ["전형방법"]

    if not plan.universities and re.search(
            r"(?:가나다|[가나다]군|군).{0,6}(?:하나씩|복수|중복|몇개|몇군데|몇번|같은군|다쓸|다써|세개|3개|두개|2개|두곳|두군데|두대학)"
            r"|정시.{0,6}(?:몇개|몇군데|몇번|몇장).{0,4}(?:지원|쓸|써|넣|낼|내)", text):
        plan.intent = "group_rule"  # The 가·나·다 rule is the same for every university.
        return plan
    if "편입" in text and not ("이번주" in text and "접수" in text and "대학" in text and not explicit):
        plan.intent = "transfer"
        plan.rounds = ["편입"]
        plan.keywords = ["원서접수"] if "접수" in text else plan.topics
        return plan
    if "이번주" in text and (("접수" in text and ("원서" in text or "대학" in text))
                            or re.search(r"원서(?:를)?(?:낼|내|넣|쓸|쓰)", text)):
        plan.intent = "weekly_applications"
        plan.universities = list(dict.fromkeys(explicit))
        plan.rounds = [r for r in ("수시", "정시", "편입") if r in text]
        plan.keywords = ["원서접수"]
        return plan

    # Background goals and explicitly excluded units must not become targets.
    target_text = re.sub(r"타\s*학교.*?목표[^,?.]*?건국", "건국", question)
    majors = re.findall(r"[가-힣A-Za-z·]+(?:학과|학부|전공|예과|미술과|화과|조소과|디자인과|교육과)|(?<![가-힣])(?:디자인과|조소과)", target_text)
    excluded_majors = [m for m in majors if re.search(re.escape(m) + r"\s*(?:은|는|을|를)?\s*(?:말고|제외|빼고)", target_text)]
    if excluded_majors:
        plan.constraints["excluded_majors"] = list(dict.fromkeys(excluded_majors))
    majors = [m for m in majors if m not in excluded_majors]
    if "컴공" in text:
        majors.append("컴퓨터공학부")
    if not majors and not excluded_majors and "모집인원" in plan.topics:
        # Unrecognized, "국문과" would be answered from whichever number is nearby.
        majors += [name for pattern, name in _SHORT_MAJORS if re.search(pattern, text)]
    plan.majors = list(dict.fromkeys(majors))
    if any(term in text for term in _MOTIVATION) and not explicit:
        plan.intent = "study"
        plan.universities, plan.rounds, plan.topics = [], [], []
        plan.keywords = ["공부법"]
        plan.constraints["motivation"] = True
        return plan
    if any(term in text for term in ("공부법", "학습법", "공부방법", "공부하는법", "어떻게공부")):
        plan.intent = "study"
        plan.universities = explicit
        plan.rounds = [r for r in ("수시", "정시") if r in text]
        campus = next((c for c in ("천안", "죽전") if c in text), "")
        plan.keywords = [c for c in [campus, *plan.majors, "공부법"] if c]
        return plan
    original = [k for k in values(ner, "KEYWORD") if k not in excluded_majors]
    if target_text != question:
        original = [k for k in original if k in target_text]
    plan.keywords = list(dict.fromkeys(plan.majors + plan.topics + original))

    no_practical = bool(re.search(r"비실기|실기(?:시험|고사|전형)?(?:를|가|은|는)?(?:없는|없이|안보|안봐|보지않)", text))
    art = any(term in text for term in ("미대", "미술대학")) or (
        no_practical and any(term in text for term in ("미술", "디자인")))
    if art:
        plan.intent = "discovery"
        plan.topics = list(dict.fromkeys(plan.topics + ["전형방법"]))
        plan.keywords = list(dict.fromkeys(plan.keywords + ["실기", "전형방법"]))
        plan.constraints["art"] = True
        if no_practical:
            plan.constraints["no_practical"] = True
        percentages = parse_percentages(text)
        if percentages:
            plan.constraints["percentages"] = percentages
            minimum = next((c for c in percentages if c["operator"] == "ge"), None)
            if minimum:
                plan.constraints.update(component=minimum["component"], minimum_percent=minimum["value"])
        missing_component = bool(re.search(r"\d+(?:\.\d+)?(?:%|퍼센트|프로)", text)) and not percentages
        incompatible = invalid_conditions(percentages)
        stages = list(dict.fromkeys(re.findall(r"1단계|2단계|일괄합산", text)))
        if percentages and len(stages) == 1:
            plan.constraints["stage"] = stages[0]
        ambiguous_stages = bool(percentages) and len(stages) > 1
        if plan.constraints.get("no_practical") and any(
                c["component"] == "실기" and ((c["operator"] in ("ge", "eq") and c["value"] > 0)
                                            or (c["operator"] == "gt" and c["value"] >= 0)) for c in percentages):
            incompatible = True
        if missing_component or incompatible or ambiguous_stages:
            plan.intent = "clarify_constraints"
            plan.constraints["clarification"] = (
                "어느 반영 항목의 비율을 말씀하신 건가요? 실기 또는 수능과 원하는 비율 범위를 함께 알려주세요."
                if missing_component else
                "반영 비율을 확인할 단계를 구분해 주세요. 1단계와 2단계 중 원하는 단계와 조건을 각각 알려주세요."
                if ambiguous_stages else
                "입력하신 반영 비율 조건을 함께 만족할 수 없습니다. 0~100% 범위에서 실기·수능 조건을 다시 말씀해 주세요."
            )

    feasibility = any(s in text for s in _FEASIBILITY)
    counseling = feasibility or any(s in text for s in ("메리트", "더좋", "고민", "붙기쉬", "잘붙", "불이익", "불리", "괜찮을까", "가능할까", "힘들까"))
    if counseling:
        if feasibility and "등급" in text:
            plan.advice = ("내신 등급 하나만으로 합격 가능성을 판단하기는 어려워요. 수시 학생부종합전형은 성적과 함께 과목 이수와 활동 내용을 보고, "
                           "정시는 주로 수능 성적으로 선발해서 같은 등급이라도 전형에 따라 결과가 달라져요.")
        elif "물리" in text or "불이익" in text:
            plan.advice = "과목 하나를 듣지 않았다는 사실이나 내신 등급만으로 불이익의 크기나 합격 가능성을 판단하기는 어려워요. 지원하려는 전형에서 관련 과목 이수를 어떻게 평가하는지 확인하고, 실제로 선택한 과목에서 어떤 공부를 했는지 함께 살펴보면 좋아요."
        elif any(s in text for s in ("붙기쉬", "잘붙", "정시")):
            plan.advice = "지금 말씀해 주신 정보만으로 어느 대학이 더 유리한지 판단하기는 어려워요. 먼저 영역별 성적을 각 대학 기준으로 환산해 보세요. 그 점수를 같은 전형과 모집단위의 공식 입시결과와 비교하면 지원 계획을 세우는 데 도움이 돼요."
        else:
            plan.advice = "대학을 고를 때는 희망 전공과 진로에 맞는 교육과정부터 비교해 보면 좋아요. 생활비와 통학·이주 가능성도 함께 생각해 보고요. 지원 가능성은 성적과 지원 전형을 확인한 뒤 따로 살펴볼게요."
        if not plan.topics:
            plan.intent = "counseling"
    if any(s in text for s in ("경쟁률", "백분위", "예비번호", "미달")) and not plan.topics:
        plan.intent = "external_data"
    if any(s in text for s in ("경영관", "시설", "캠퍼스위치")) and not plan.topics:
        plan.intent = "campus"
    if re.fullmatch(r"(?:나)?(?:심심해|안녕|안녕하세요|고마워)[.!?~]*", text):
        plan.intent = "smalltalk"
    if not explicit and (plan.intent == "fact" or plan.constraints.get("art")):
        other = next((n for n in UNSUPPORTED_UNIVERSITIES if n.lower() in text.lower()), "")
        match = _OTHER_UNIVERSITY.search(text)
        if not other and match and not any(match.group(1) + "대" in names for names in UNIVERSITIES.values()):
            other = match.group(0)
        if other:
            plan.intent = "unsupported_university"
            plan.universities = []
            plan.constraints["unsupported_university"] = other
            return plan
    if not plan.keywords and plan.intent == "fact":
        plan.intent = "clarify"
    if not plan.universities and plan.intent == "fact":
        plan.intent = "clarify"
    return plan


def local_response(plan):
    """No generated university facts may escape the document evidence path."""
    if plan.intent == "weekly_applications":
        from admission_calendar import weekly_applications
        return weekly_applications(plan.universities, plan.rounds), "답변 생성"
    if plan.intent == "unsupported_university":
        name = plan.constraints["unsupported_university"]
        return (f"{name}{_topic_particle(name)} 아직 제가 가진 모집요강에 없어서 정확히 확인해 드리기 어려워요. "
                f"지금은 {'·'.join(supported_universities())} 모집요강을 확인할 수 있어요. "
                f"{name} 정보는 해당 대학 입학처의 최신 모집요강에서 확인해 주세요."), "답변 생성"
    if plan.intent == "study" and plan.constraints.get("motivation"):
        return ("공부하기 싫은 날이 있는 건 자연스러운 일이에요. 오늘은 목표를 아주 작게 잡아 보면 어떨까요? "
                "타이머를 25분만 맞추고 가장 부담 없는 과목 한 단원만 해 보는 거예요. 끝나면 5분 쉬고, "
                "한 번 더 할 수 있으면 하고 아니면 거기서 멈춰도 괜찮아요. 하기 싫은 이유가 특정 과목이 막혀서인지, "
                "많이 지쳐서인지 알려주시면 거기에 맞춰 방법을 같이 찾아볼게요."), "답변 생성"
    if plan.intent == "study":
        if any(term in plan.question for term in ("미술", "미대", "회화", "조소")):
            target = " ".join(plan.universities + [k for k in plan.keywords if k != "공부법"] + plan.rounds)
            return (f"{target + ' ' if target else ''}준비라면, 이번 주에는 가장 자주 막히는 부분 하나부터 잡아보면 좋아요. "
                    "수능 공부는 최근 모의고사에서 틀린 문제 하나를 골라 어디서 풀이가 막혔는지 표시해 보세요. "
                    "실기도 준비하고 있다면 지난 작품을 보면서 시간이 가장 오래 걸린 단계만 따로 연습해 보세요."), "답변 생성"
        return ("최근에 틀린 문제 하나로 시작해 볼까요? 해설을 덮고 다시 풀면서 어디서 막히는지 살펴보세요. "
                "개념이 잘 떠오르지 않으면 교과서 예제부터 복습해 보세요. 개념은 아는데 첫 줄을 쓰기 어렵다면 "
                "해설의 첫 단계만 보고 나머지를 직접 풀어 보는 게 좋아요."), "답변 생성"
    if plan.intent == "transfer":
        from admission_calendar import transfer_application_answer
        answer = transfer_application_answer(plan)
        if answer:
            return answer, "답변 생성"
        school = "·".join(plan.universities)
        subject = "원서접수 기간을" if "원서접수" in plan.keywords else "모집 정보를"
        return (f"보유 자료에서는 {school + ' ' if school else ''}편입 {subject} 확인할 수 없습니다. "
                "입학처의 해당 학년도 편입학 모집요강을 확인해 주세요."), "답변 생성"
    if plan.intent == "group_rule":
        return ("정시는 가·나·다군마다 한 대학씩 지원할 수 있어서 최대 3곳까지 원서를 낼 수 있어요. "
                "같은 군에서 두 대학에 지원하면 안 되고, 산업대학·전문대학은 이 제한을 받지 않아요. "
                "학과가 어느 군에 있는지는 대학마다 다르니, 가고 싶은 대학을 알려주시면 군을 확인해 드릴게요."), "답변 생성"
    if plan.intent == "clarify_constraints":
        return plan.constraints["clarification"], "재질문"
    if plan.intent == "smalltalk":
        return "궁금했던 학과나 대학 이야기를 해볼까요? 저는 대학 입시와 전형 정보를 함께 살펴드릴 수 있어요.", "답변 생성"
    if plan.intent == "counseling":
        return plan.advice, "답변 생성"
    if plan.intent == "external_data":
        return ("보유한 모집요강에서는 입시결과를 확인하기 어려워요. 대학 입학처의 공식 입시결과에서 "
                "같은 학년도·전형·모집단위에 해당하는 항목을 확인해 보세요."), "답변 생성"
    if plan.intent == "campus":
        return "건물 위치와 시설은 모집요강으로 확인하기 어렵습니다. 해당 대학의 공식 캠퍼스 지도와 시설 안내에서 확인해야 합니다.", "답변 생성"
    if plan.intent == "clarify":
        if not plan.universities:
            return "어느 대학의 전형을 확인해 드릴까요?", "재질문"
        return "궁금한 학과나 항목을 말씀해 주세요. 모집인원, 전형방법, 지원자격, 제출서류 등을 확인할 수 있습니다.", "재질문"
    return None


def _topic_particle(word):
    last = word[-1]
    if "가" <= last <= "힣":
        return "은" if (ord(last) - 0xAC00) % 28 else "는"
    return "는"


def supported_universities():
    """Universities that have at least one registered admissions guide."""
    from admission_year import catalog, record_key
    from utils.mapping_loader import load_slugmap
    slugs = {record_key(r)[0] for r in catalog()}
    return [u for u, slug in load_slugmap()["UNI_SLUG"].items() if slug in slugs]
