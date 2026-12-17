"""Conversation framing around verified facts; never rewrite evidence or numbers."""

import re

from llm.conversation import next_counseling_question


def present_answer(answer, plan, decision):
    if decision == "재질문" or not answer or plan.intent == "unsupported_university":
        return answer

    # These prompts ask for the student's context, not an ungrounded prediction.
    if plan.intent == "counseling" or plan.advice:
        return answer + "\n\n" + next_counseling_question(plan)
    if plan.intent == "external_data" and not re.search(r"20\d{2}\s*학년도", plan.question):
        return answer + "\n\n몇 학년도 입시결과가 궁금하세요?"
    return answer
