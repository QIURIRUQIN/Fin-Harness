from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from .io_utils import read_jsonl
from .models import QuestionRubric, RunRecord


def normalize_question(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _run_id(path: Path) -> str:
    label = path.parent.name if path.name == "results.json" else path.stem
    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-") or "run"
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:8]
    return f"{label}-{digest}"


def _load_container(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        records = value
    elif isinstance(value, dict) and isinstance(value.get("results"), list):
        records = value["results"]
    elif isinstance(value, dict):
        records = [value]
    else:
        raise ValueError(f"Unsupported JSON container in {path}")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError(f"Every result in {path} must be an object")
    return records


def _failure_reason(outer: dict[str, Any], result: dict[str, Any], answer: str) -> str | None:
    outer_success = outer.get("success")
    inner_success = result.get("success")
    success = inner_success if inner_success is not None else outer_success
    stop_reason = str(result.get("stop_reason") or outer.get("stop_reason") or "")
    if success is False:
        error = result.get("final_error") or outer.get("error")
        if isinstance(error, dict):
            return str(error.get("type") or error.get("message") or stop_reason or "run_failed")
        return str(error or stop_reason or "run_failed")
    if stop_reason in {"max_time", "max_turns", "timeout"}:
        return stop_reason
    if not answer.strip():
        return "empty_final_answer"
    return None


def _record_from_result(
    *,
    run_id: str,
    rubric: QuestionRubric,
    outer: dict[str, Any],
    source_path: Path,
) -> RunRecord:
    nested = outer.get("result")
    result = nested if isinstance(nested, dict) else outer
    raw_answer = result.get("final_answer", outer.get("final_answer", ""))
    answer = "" if raw_answer is None else str(raw_answer)
    failure = _failure_reason(outer, result, answer)

    def optional_number(name: str, cast: type[int] | type[float]):
        value = result.get(name)
        if value is None:
            return None
        try:
            return cast(value)
        except (TypeError, ValueError):
            return None

    return RunRecord(
        run_id=run_id,
        question_id=rubric.question_id,
        question=rubric.question,
        final_answer=answer,
        completed=failure is None,
        failure_reason=failure,
        source_path=str(source_path),
        total_turns=optional_number("total_turns", int),
        tool_calls_count=optional_number("tool_calls_count", int),
        error_count=optional_number("error_count", int),
        duration_seconds=optional_number("final_duration_seconds", float),
        raw=outer,
    )


def load_run(path: str | Path, rubrics: list[QuestionRubric]) -> tuple[str, list[RunRecord]]:
    """Load one rollout run from results.json/JSONL or a run directory.

    A directory should contain either ``results.json`` or immediate
    ``qXXX/result.json`` children. Question text is matched exactly after Unicode
    and whitespace normalization; directory names can match an explicit rubric ID.
    """
    requested = Path(path)
    if requested.is_dir():
        aggregate = requested / "results.json"
        if aggregate.exists():
            source = aggregate
            raw_records = _load_container(source)
            individual_mode = False
        else:
            question_files = sorted(requested.glob("q*/result.json"))
            if not question_files:
                raise FileNotFoundError(
                    f"No results.json or qXXX/result.json files found in {requested}"
                )
            source = requested
            raw_records = []
            for question_file in question_files:
                value = json.loads(question_file.read_text(encoding="utf-8"))
                if not isinstance(value, dict):
                    raise ValueError(f"Expected object in {question_file}")
                value = dict(value)
                value["_question_dir"] = question_file.parent.name
                value["_source_path"] = str(question_file)
                raw_records.append(value)
            individual_mode = True
    else:
        if not requested.exists():
            raise FileNotFoundError(requested)
        source = requested
        raw_records = _load_container(source)
        individual_mode = False

    run_id = _run_id(source)
    by_text = {normalize_question(item.question): item for item in rubrics}
    by_id = {item.question_id: item for item in rubrics}
    loaded: dict[str, RunRecord] = {}

    for position, raw in enumerate(raw_records, 1):
        rubric: QuestionRubric | None = None
        question_text = raw.get("question")
        if isinstance(question_text, str) and question_text.strip():
            rubric = by_text.get(normalize_question(question_text))
            if rubric is None:
                raise ValueError(
                    f"Result {position} in {source} does not exactly match a rubric question: "
                    f"{question_text[:160]!r}"
                )
        elif individual_mode:
            q_dir = str(raw.get("_question_dir", ""))
            match = re.fullmatch(r"q(\d+)", q_dir, re.IGNORECASE)
            if match:
                rubric = by_id.get(q_dir.lower()) or by_id.get(f"q{int(match.group(1)):03d}")
        if rubric is None:
            raise ValueError(f"Cannot identify rubric question for result {position} in {source}")
        if rubric.question_id in loaded:
            raise ValueError(f"Duplicate result for {rubric.question_id} in run {run_id}")
        result_source = Path(str(raw.get("_source_path", source)))
        loaded[rubric.question_id] = _record_from_result(
            run_id=run_id,
            rubric=rubric,
            outer=raw,
            source_path=result_source,
        )

    ordered = [loaded[item.question_id] for item in rubrics if item.question_id in loaded]
    return run_id, ordered

