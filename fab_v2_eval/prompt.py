from __future__ import annotations

import json

from .models import QuestionRubric


PROMPT_VERSION = "fab-v2-compatible-judge-v1"

SYSTEM_PROMPT = """You are an exacting evaluator of financial-research answers.

Evaluate only the candidate FINAL ANSWER against each supplied rubric check. Do
not solve the question yourself, use outside knowledge, browse, or give credit
for facts that are merely implied by the question or rubric. A fact must be
stated in, or directly and unambiguously derivable from, the final answer.

Rules:
1. Grade every check independently as PASS or FAIL. A check is all-or-nothing.
2. If one check contains several requirements, all must be met for PASS.
3. Require the correct entity, period, metric definition, sign, currency, unit,
   scale, and conclusion. A matching number attached to the wrong quantity fails.
4. Accept equivalent units (for example 350 bps and 3.5 percentage points) and
   harmless formatting differences, but use strict financial precision. Do not
   excuse material rounding drift or confuse percent with percentage points.
5. A correct conclusion supported by materially incorrect inputs fails a check
   that requires the inputs, method, or explanation.
6. If the answer contains a material contradiction to a required fact, FAIL the
   affected check even if the correct fact also appears elsewhere.
7. Missing, empty, procedural-only, refusal, or error-only answers fail all checks.
8. Ignore the trajectory: it is not provided and cannot satisfy the rubric.

Return one JSON object and no markdown. It must have exactly this shape:
{"checks":[{"check_id":"q001_c01","verdict":"PASS","reason":"brief reason","answer_evidence":"short quote or empty string","confidence":0.0}]}

Return every requested check_id exactly once. confidence must be between 0 and 1.
"""


def build_user_prompt(rubric: QuestionRubric, final_answer: str) -> str:
    # We intentionally omit severity and must-pass labels so they cannot bias the
    # judge's correctness threshold. Those fields are applied by the scorer.
    checks = [
        {"check_id": check.check_id, "criteria": check.criteria}
        for check in rubric.checks
    ]
    return "\n".join(
        [
            "QUESTION:",
            rubric.question,
            "",
            "RUBRIC CHECKS:",
            json.dumps(checks, ensure_ascii=False),
            "",
            "FINAL ANSWER:",
            final_answer if final_answer.strip() else "<EMPTY_FINAL_ANSWER>",
        ]
    )

