from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RubricCheck:
    check_id: str
    criteria: str
    severity: float
    must_pass: bool
    operator: str
    modifiers: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuestionRubric:
    question_id: str
    question: str
    category: str
    expert_time_minutes: float | None
    checks: tuple[RubricCheck, ...]


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    question_id: str
    question: str
    final_answer: str
    completed: bool
    failure_reason: str | None
    source_path: str
    total_turns: int | None = None
    tool_calls_count: int | None = None
    error_count: int | None = None
    duration_seconds: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class JudgeSpec:
    name: str
    model: str
    base_url: str
    api_key: str
    endpoint: str = "/chat/completions"
    extra_body: dict[str, Any] = field(default_factory=dict)

    @property
    def url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.endpoint.lstrip('/')}"


@dataclass(frozen=True)
class OutputPaths:
    root: Path

    @property
    def judge_results(self) -> Path:
        return self.root / "judge_results.jsonl"

    @property
    def judge_errors(self) -> Path:
        return self.root / "judge_errors.jsonl"

    @property
    def per_check(self) -> Path:
        return self.root / "per_check.jsonl"

    @property
    def per_question(self) -> Path:
        return self.root / "per_question.jsonl"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics.json"

