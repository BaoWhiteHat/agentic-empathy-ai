"""Narrow input-type shim for frozen LongMemEval supplementary lexical scoring.

The official GPT-4o yes/no prompt is left byte-for-byte equivalent: it receives
the same displayed numeric reference value. This shim only converts numeric
reference answers to their display string for the non-primary lexical metric.
"""
from __future__ import annotations


def install() -> None:
    from backend.evaluate.unified import longmemeval
    from backend.evaluate.unified import deterministic

    frozen_lexical = longmemeval.lexical

    def display_string_lexical(answer, response):
        if isinstance(answer, str):
            normalized_answer = answer
        elif isinstance(answer, (int, float)) and not isinstance(answer, bool):
            normalized_answer = str(answer)
        else:
            raise TypeError(f"Unsupported LongMemEval answer type: {type(answer).__name__}")
        return frozen_lexical(normalized_answer, response)

    longmemeval.lexical = display_string_lexical
    deterministic.lexical = display_string_lexical


def assert_official_prompt_invariance(cases: list[dict]) -> dict:
    from backend.evaluate.unified.longmemeval_prompt import get_anscheck_prompt

    affected = []
    for case in cases:
        answer = case["reference"].get("answer")
        if isinstance(answer, str):
            continue
        if not isinstance(answer, (int, float)) or isinstance(answer, bool):
            raise TypeError(f"Unsupported LongMemEval answer type: {type(answer).__name__}")
        reference = case["reference"]
        question = case["input"]["message"]
        abstention = reference.get("abstention", False)
        before = get_anscheck_prompt(case["category"], question, answer, "response", abstention)
        after = get_anscheck_prompt(case["category"], question, str(answer), "response", abstention)
        if before != after:
            raise ValueError("Numeric-answer coercion changes the frozen official judge prompt")
        affected.append(case["case_id"])
    return {"official_prompt_invariance_verified": True,
            "numeric_reference_cases": len(affected),
            "affected_case_ids": sorted(affected),
            "only_supplementary_metric_coerced": True}
