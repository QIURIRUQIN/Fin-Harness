from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .models import QuestionRubric, RubricCheck


def rubric_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _as_float(value: Any, *, field_name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field_name}: {value!r}") from exc
    if result <= 0:
        raise ValueError(f"{field_name} must be positive, got {result}")
    return result


def load_rubrics(path: str | Path) -> list[QuestionRubric]:
    """Load rubric rows, using explicit Question ID values for filtered subsets."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    required = {"Question", "Question Type", "Expert time (mins)", "Rubric"}
    if not rows:
        raise ValueError(f"Rubric CSV is empty: {path}")
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Rubric CSV is missing columns: {sorted(missing)}")

    questions: list[QuestionRubric] = []
    seen_questions: set[str] = set()
    seen_ids: set[str] = set()
    for q_index, row in enumerate(rows, 1):
        question = row["Question"].strip()
        if not question:
            raise ValueError(f"Question {q_index} is empty")
        if question in seen_questions:
            raise ValueError(f"Duplicate rubric question at row {q_index}: {question[:100]}")
        seen_questions.add(question)

        try:
            raw_checks = json.loads(row["Rubric"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid Rubric JSON at row {q_index}: {exc}") from exc
        if not isinstance(raw_checks, list) or not raw_checks:
            raise ValueError(f"Rubric at row {q_index} must be a non-empty JSON list")

        question_id = (row.get("Question ID") or "").strip() if "Question ID" in row else f"q{q_index:03d}"
        if not re.fullmatch(r"q[0-9]+", question_id):
            raise ValueError(f"Invalid Question ID at row {q_index}: {question_id!r}")
        if question_id in seen_ids:
            raise ValueError(f"Duplicate Question ID at row {q_index}: {question_id}")
        seen_ids.add(question_id)
        checks: list[RubricCheck] = []
        for c_index, raw in enumerate(raw_checks, 1):
            if not isinstance(raw, dict):
                raise ValueError(f"Rubric {question_id} check {c_index} is not an object")
            criteria = str(raw.get("criteria", "")).strip()
            if not criteria:
                raise ValueError(f"Rubric {question_id} check {c_index} has no criteria")
            modifiers = raw.get("modifiers") or {}
            if not isinstance(modifiers, dict):
                raise ValueError(f"Rubric {question_id} check {c_index} modifiers must be an object")
            severity = _as_float(modifiers.get("severity", 1), field_name="severity")
            category = str(modifiers.get("category", "")).strip().lower()
            must_pass = category in {"must_pass", "dealbreaker", "must-pass"} or bool(
                modifiers.get("must_pass", False)
            )
            checks.append(
                RubricCheck(
                    check_id=f"{question_id}_c{c_index:02d}",
                    criteria=criteria,
                    severity=severity,
                    must_pass=must_pass,
                    operator=str(raw.get("operator", "")).strip(),
                    modifiers=dict(modifiers),
                )
            )

        expert_time_raw = row["Expert time (mins)"].strip()
        questions.append(
            QuestionRubric(
                question_id=question_id,
                question=question,
                category=row["Question Type"].strip(),
                expert_time_minutes=float(expert_time_raw) if expert_time_raw else None,
                checks=tuple(checks),
            )
        )
    return questions

