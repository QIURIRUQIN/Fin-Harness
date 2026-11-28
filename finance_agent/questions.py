"""JSONL question input, preserving benchmark IDs/dates but never exposing rubrics."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dates import normalize_query_date


@dataclass(frozen=True)
class QuestionRecord:
    question: str
    question_id: str
    query_date: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def load_question_jsonl(path: str | Path, default_query_date: str | None = None) -> list[QuestionRecord]:
    if default_query_date is not None:
        default_query_date = normalize_query_date(default_query_date)
    records, seen = [], set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("each question must be a JSON object")
                question = obj.get("query", obj.get("question"))
                if not isinstance(question, str) or not question.strip():
                    raise ValueError("a nonempty query or question field is required")
                question_id = obj.get("question_id", f"q{line_number:03d}")
                if not isinstance(question_id, str) or not re.fullmatch(r"q\d+", question_id):
                    raise ValueError("question_id must use qNNN format")
                if question_id in seen:
                    raise ValueError(f"duplicate question_id: {question_id}")
                query_date = obj.get("query_date", default_query_date)
                if query_date is not None:
                    query_date = normalize_query_date(query_date)
                # A present but blank/null date should not silently fall back.
                elif "query_date" in obj:
                    raise ValueError("query_date is null")
                metadata = {key: obj[key] for key in ("query_id", "source_line") if key in obj}
                records.append(QuestionRecord(question, question_id, query_date, metadata))
                seen.add(question_id)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not records:
        raise ValueError(f"No questions in {path}")
    return records
