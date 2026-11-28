from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

from .models import QuestionRubric, RunRecord


def aggregate_question(
    rubric: QuestionRubric,
    record: RunRecord,
    judge_results: list[dict[str, Any]],
    *,
    expected_judges: int,
    quorum: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate judge votes, then apply must-pass gating and severity weights."""
    if not record.completed:
        checks = [
            {
                "run_id": record.run_id,
                "question_id": rubric.question_id,
                "check_id": check.check_id,
                "criteria": check.criteria,
                "severity": check.severity,
                "must_pass": check.must_pass,
                "consensus": "FAIL",
                "consensus_source": "automatic_execution_zero",
                "pass_votes": 0,
                "fail_votes": 0,
                "valid_votes": 0,
                "expected_judges": expected_judges,
                "unanimous": None,
                "votes": [],
            }
            for check in rubric.checks
        ]
        question = _question_row(
            rubric,
            record,
            checks,
            status="scored",
            evaluation_error=None,
            automatic_zero=True,
        )
        return checks, question

    votes_by_check: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in judge_results:
        if result.get("status") != "ok":
            continue
        judge_name = str(result.get("judge_name", ""))
        for vote in result.get("checks", []):
            if isinstance(vote, dict):
                enriched = dict(vote)
                enriched["judge_name"] = judge_name
                votes_by_check[str(vote.get("check_id", ""))].append(enriched)

    check_rows: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for check in rubric.checks:
        # One vote per configured judge. A malformed duplicate cannot count twice.
        unique_votes: dict[str, dict[str, Any]] = {}
        for vote in votes_by_check.get(check.check_id, []):
            unique_votes[str(vote.get("judge_name", ""))] = vote
        votes = list(unique_votes.values())
        pass_votes = sum(vote.get("verdict") == "PASS" for vote in votes)
        fail_votes = sum(vote.get("verdict") == "FAIL" for vote in votes)
        if pass_votes >= quorum:
            consensus = "PASS"
        elif fail_votes >= quorum:
            consensus = "FAIL"
        else:
            consensus = "UNRESOLVED"
            unresolved.append(check.check_id)
        check_rows.append(
            {
                "run_id": record.run_id,
                "question_id": rubric.question_id,
                "check_id": check.check_id,
                "criteria": check.criteria,
                "severity": check.severity,
                "must_pass": check.must_pass,
                "consensus": consensus,
                "consensus_source": "judge_majority",
                "pass_votes": pass_votes,
                "fail_votes": fail_votes,
                "valid_votes": len(votes),
                "expected_judges": expected_judges,
                "unanimous": len(votes) == expected_judges
                and len({vote.get("verdict") for vote in votes}) == 1,
                "votes": votes,
            }
        )

    if unresolved:
        question = _question_row(
            rubric,
            record,
            check_rows,
            status="evaluation_error",
            evaluation_error=f"No quorum for checks: {', '.join(unresolved)}",
            automatic_zero=False,
        )
    else:
        question = _question_row(
            rubric,
            record,
            check_rows,
            status="scored",
            evaluation_error=None,
            automatic_zero=False,
        )
    return check_rows, question


def _question_row(
    rubric: QuestionRubric,
    record: RunRecord,
    checks: list[dict[str, Any]],
    *,
    status: str,
    evaluation_error: str | None,
    automatic_zero: bool,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "run_id": record.run_id,
        "question_id": rubric.question_id,
        "question": rubric.question,
        "category": rubric.category,
        "status": status,
        "evaluation_error": evaluation_error,
        "automatic_zero": automatic_zero,
        "execution_completed": record.completed,
        "execution_failure_reason": record.failure_reason,
        "source_path": record.source_path,
        "total_turns": record.total_turns,
        "tool_calls_count": record.tool_calls_count,
        "error_count": record.error_count,
        "duration_seconds": record.duration_seconds,
        "check_count": len(checks),
    }
    if status != "scored":
        return {
            **base,
            "passed_checks": None,
            "weighted_score_before_gate": None,
            "partial_credit": None,
            "all_pass": None,
            "must_pass_failed": None,
            "failed_must_pass_checks": [],
        }

    passed = [row for row in checks if row["consensus"] == "PASS"]
    failed_must_pass = [
        row["check_id"]
        for row in checks
        if row["must_pass"] and row["consensus"] != "PASS"
    ]
    total_weight = sum(float(row["severity"]) for row in checks)
    passed_weight = sum(float(row["severity"]) for row in passed)
    weighted_before_gate = passed_weight / total_weight if total_weight else 0.0
    must_pass_failed = bool(failed_must_pass)
    partial_credit = 0.0 if must_pass_failed else weighted_before_gate
    all_pass = len(passed) == len(checks)
    return {
        **base,
        "passed_checks": len(passed),
        "weighted_score_before_gate": weighted_before_gate,
        "partial_credit": partial_credit,
        "all_pass": all_pass,
        "must_pass_failed": must_pass_failed,
        "failed_must_pass_checks": failed_must_pass,
    }


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _pct(value: float | None) -> float | None:
    return None if value is None else 100.0 * value


def _category_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["category"])].append(row)
    result: dict[str, dict[str, Any]] = {}
    for category, items in sorted(grouped.items()):
        scored = [item for item in items if item["status"] == "scored"]
        result[category] = {
            "questions_present": len(items),
            "questions_scored": len(scored),
            "partial_credit_pct": _pct(_mean([float(item["partial_credit"]) for item in scored])),
            "all_pass_pct": _pct(_mean([float(item["all_pass"]) for item in scored])),
        }
    return result


def compute_metrics(
    question_rows: list[dict[str, Any]],
    check_rows: list[dict[str, Any]],
    *,
    expected_questions_per_run: int,
) -> dict[str, Any]:
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in question_rows:
        by_run[str(row["run_id"])].append(row)

    run_metrics: dict[str, dict[str, Any]] = {}
    for run_id, rows in sorted(by_run.items()):
        scored = [row for row in rows if row["status"] == "scored"]
        execution_completed = [row for row in rows if row["execution_completed"]]
        partial = [float(row["partial_credit"]) for row in scored]
        all_pass = [float(row["all_pass"]) for row in scored]
        zeros = [float(row["partial_credit"] == 0) for row in scored]
        gate_zeros = [float(bool(row["must_pass_failed"])) for row in scored]
        turns = [float(row["total_turns"]) for row in rows if row["total_turns"] is not None]
        tools = [
            float(row["tool_calls_count"])
            for row in rows
            if row["tool_calls_count"] is not None
        ]
        errors = [float(row["error_count"]) for row in rows if row["error_count"] is not None]
        run_metrics[run_id] = {
            "questions_expected": expected_questions_per_run,
            "questions_present": len(rows),
            "questions_scored": len(scored),
            "evaluation_errors": len(rows) - len(scored),
            "is_complete_evaluation": len(rows) == expected_questions_per_run
            and len(scored) == expected_questions_per_run,
            "execution_completion_rate_pct": _pct(len(execution_completed) / len(rows)) if rows else None,
            "partial_credit_pct": _pct(_mean(partial)),
            "all_pass_pct": _pct(_mean(all_pass)),
            "zero_rate_pct": _pct(_mean(zeros)),
            "must_pass_zero_rate_pct": _pct(_mean(gate_zeros)),
            "average_turns": _mean(turns),
            "average_tool_calls": _mean(tools),
            "average_reported_errors": _mean(errors),
            "by_category": _category_metrics(rows),
        }

    valid_run_scores = [
        float(metrics["partial_credit_pct"])
        for metrics in run_metrics.values()
        if metrics["is_complete_evaluation"] and metrics["partial_credit_pct"] is not None
    ]
    valid_all_pass = [
        float(metrics["all_pass_pct"])
        for metrics in run_metrics.values()
        if metrics["is_complete_evaluation"] and metrics["all_pass_pct"] is not None
    ]
    sem = None
    if len(valid_run_scores) >= 2:
        sem = statistics.stdev(valid_run_scores) / math.sqrt(len(valid_run_scores))

    judged_checks = [row for row in check_rows if row["consensus_source"] == "judge_majority"]
    unanimous = [row for row in judged_checks if row["unanimous"] is True]
    unresolved = [row for row in judged_checks if row["consensus"] == "UNRESOLVED"]
    return {
        "scoring_protocol": {
            "primary": "dealbreaker-gated severity-weighted partial credit",
            "secondary": "all-pass",
            "jury_aggregation": "per-check majority vote",
            "compatibility_note": (
                "Compatible reconstruction from public FAB v2 disclosures; not the proprietary "
                "official finance_agent_v2_operator."
            ),
        },
        "runs": run_metrics,
        "multi_run": {
            "complete_runs": len(valid_run_scores),
            "partial_credit_mean_pct": _mean(valid_run_scores),
            "partial_credit_sem_pct": sem,
            "all_pass_mean_pct": _mean(valid_all_pass),
        },
        "judge_agreement": {
            "judged_checks": len(judged_checks),
            "unanimous_checks": len(unanimous),
            "unanimous_rate_pct": _pct(len(unanimous) / len(judged_checks))
            if judged_checks
            else None,
            "unresolved_checks": len(unresolved),
        },
    }

