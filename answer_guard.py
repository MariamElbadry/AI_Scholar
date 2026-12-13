"""Validate the model's numeric citation markers against retrieved passages."""
import re

CITATION = re.compile(r"\[([0-9]+)\]")


def guard_answer(answer, valid_numbers):
    valid = {str(number) for number in valid_numbers}
    refs = CITATION.findall(answer)
    matched = any(ref in valid for ref in refs)
    if not matched:
        return "I couldn’t verify the answer against these papers. Review the related research below."
    if all(ref in valid for ref in refs):
        return answer
    cleaned = re.sub(r" +([.,;:!?])", r"\1", CITATION.sub(
        lambda match: match[0] if match[1] in valid else "", answer))
    warning = "Note: Some citation markers could not be matched and were removed. Please verify those claims in the papers."
    return f"{warning}\n\n{cleaned}"
