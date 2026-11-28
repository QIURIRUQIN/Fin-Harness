from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional convenience only
    load_dotenv = None

from .inputs import load_run
from .io_utils import append_jsonl, read_jsonl, write_json_atomic, write_jsonl_atomic
from .judge import AsyncJudgeClient
from .models import JudgeSpec, OutputPaths, QuestionRubric, RunRecord
from .prompt import PROMPT_VERSION
from .rubric import load_rubrics, rubric_sha256
from .scoring import aggregate_question, compute_metrics

logger = logging.getLogger(__name__)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else None


def _judge_specs(args: argparse.Namespace) -> list[JudgeSpec]:
    if args.judge_config:
        payload = json.loads(Path(args.judge_config).read_text(encoding="utf-8"))
        raw_judges = payload.get("judges") if isinstance(payload, dict) else None
        if not isinstance(raw_judges, list) or not raw_judges:
            raise ValueError("--judge-config must contain a non-empty judges list")
        specs: list[JudgeSpec] = []
        for index, raw in enumerate(raw_judges, 1):
            if not isinstance(raw, dict):
                raise ValueError(f"Judge config entry {index} is not an object")
            api_key = raw.get("api_key")
            api_key_env = raw.get("api_key_env")
            if not api_key and api_key_env:
                api_key = _env(str(api_key_env))
            if not api_key:
                raise ValueError(
                    f"Judge {index} has no api_key; set api_key or api_key_env in the config"
                )
            model = str(raw.get("model", "")).strip()
            base_url = str(raw.get("base_url", "")).strip()
            if not model or not base_url:
                raise ValueError(f"Judge {index} requires model and base_url")
            specs.append(
                JudgeSpec(
                    name=str(raw.get("name") or model),
                    model=model,
                    base_url=base_url,
                    api_key=str(api_key),
                    endpoint=str(raw.get("endpoint") or "/chat/completions"),
                    extra_body=dict(raw.get("extra_body") or {}),
                )
            )
    else:
        models = args.judge_model or []
        if not models and _env("FAB_V2_JUDGE_MODELS"):
            models = [item.strip() for item in _env("FAB_V2_JUDGE_MODELS").split(",") if item.strip()]
        base_url = args.judge_base_url or _env("FAB_V2_JUDGE_BASE_URL")
        api_key = args.judge_api_key or _env(args.judge_api_key_env) or _env("FAB_V2_JUDGE_API_KEY")
        if not models:
            raise ValueError("Provide --judge-model (repeatable) or --judge-config")
        if not base_url:
            raise ValueError("Provide --judge-base-url or FAB_V2_JUDGE_BASE_URL")
        if not api_key:
            raise ValueError(
                f"Provide --judge-api-key or set {args.judge_api_key_env}/FAB_V2_JUDGE_API_KEY"
            )
        counts: dict[str, int] = {}
        specs = []
        for model in models:
            counts[model] = counts.get(model, 0) + 1
            suffix = f"-{counts[model]}" if counts[model] > 1 else ""
            specs.append(
                JudgeSpec(
                    name=f"{model}{suffix}",
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    endpoint=args.judge_endpoint,
                )
            )

    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"Judge names must be unique: {names}")
    return specs


def _prepare_output(paths: OutputPaths, *, resume: bool, overwrite: bool) -> None:
    if paths.root.exists() and not paths.root.is_dir():
        raise NotADirectoryError(f"Output path exists but is not a directory: {paths.root}")
    existing = paths.root.exists() and any(paths.root.iterdir())
    if existing and overwrite:
        shutil.rmtree(paths.root)
    elif existing and not resume:
        raise FileExistsError(
            f"Output directory is not empty: {paths.root}. Use --resume or --overwrite."
        )
    paths.root.mkdir(parents=True, exist_ok=True)


def _judge_fingerprint(spec: JudgeSpec, args: argparse.Namespace) -> str:
    stable = {
        "name": spec.name,
        "model": spec.model,
        "base_url": spec.base_url,
        "endpoint": spec.endpoint,
        "extra_body": spec.extra_body,
        "max_tokens": args.judge_max_tokens,
        "temperature": args.judge_temperature,
        "json_mode": args.judge_json_mode,
    }
    return _sha256_text(json.dumps(stable, sort_keys=True, separators=(",", ":")))


def _resume_key(result: dict[str, Any]) -> tuple[str, str, str, str, str, str, str]:
    return (
        str(result.get("run_id", "")),
        str(result.get("question_id", "")),
        str(result.get("judge_name", "")),
        str(result.get("judge_fingerprint", "")),
        str(result.get("answer_sha256", "")),
        str(result.get("rubric_sha256", "")),
        str(result.get("prompt_version", "")),
    )


async def _evaluate(args: argparse.Namespace) -> int:
    rubrics = load_rubrics(args.rubric_csv)
    rubric_by_id = {rubric.question_id: rubric for rubric in rubrics}
    rubric_digest = rubric_sha256(args.rubric_csv)
    specs = _judge_specs(args)
    judge_fingerprints = {spec.name: _judge_fingerprint(spec, args) for spec in specs}
    quorum = args.quorum if args.quorum is not None else len(specs) // 2 + 1
    if quorum < 1 or quorum > len(specs):
        raise ValueError(f"--quorum must be between 1 and {len(specs)}")

    paths = OutputPaths(Path(args.output_dir))
    _prepare_output(paths, resume=args.resume, overwrite=args.overwrite)

    runs: list[tuple[str, list[RunRecord]]] = []
    run_ids: set[str] = set()
    for result_path in args.results:
        run_id, records = load_run(result_path, rubrics)
        if run_id in run_ids:
            raise ValueError(f"Duplicate run id generated for {result_path}: {run_id}")
        run_ids.add(run_id)
        if not args.allow_partial and len(records) != len(rubrics):
            present = {record.question_id for record in records}
            missing = [rubric.question_id for rubric in rubrics if rubric.question_id not in present]
            raise ValueError(
                f"Run {result_path} contains {len(records)}/{len(rubrics)} rubric questions; "
                f"missing {missing}. Use --allow-partial only for diagnostic subset scoring."
            )
        runs.append((run_id, records))

    existing_ok: dict[tuple[str, str, str, str, str, str, str], dict[str, Any]] = {}
    if args.resume:
        for result in read_jsonl(paths.judge_results):
            if result.get("status") == "ok":
                existing_ok[_resume_key(result)] = result

    jobs: list[tuple[RunRecord, QuestionRubric, JudgeSpec, str]] = []
    for _, records in runs:
        for record in records:
            if not record.completed:
                continue
            answer_digest = _sha256_text(record.final_answer)
            for spec in specs:
                key = (
                    record.run_id,
                    record.question_id,
                    spec.name,
                    judge_fingerprints[spec.name],
                    answer_digest,
                    rubric_digest,
                    PROMPT_VERSION,
                )
                if key not in existing_ok:
                    jobs.append((record, rubric_by_id[record.question_id], spec, answer_digest))

    logger.info(
        "Loaded %d run(s), %d question result(s), %d judge(s), %d pending judge request(s)",
        len(runs),
        sum(len(records) for _, records in runs),
        len(specs),
        len(jobs),
    )

    semaphore = asyncio.Semaphore(args.judge_concurrency)
    write_lock = asyncio.Lock()
    completed_jobs = 0

    async with AsyncExitStack() as stack:
        clients = {
            spec.name: await stack.enter_async_context(
                AsyncJudgeClient(
                    spec,
                    timeout_seconds=args.judge_timeout_seconds,
                    max_retries=args.judge_max_retries,
                    max_tokens=args.judge_max_tokens,
                    temperature=args.judge_temperature,
                    json_mode=args.judge_json_mode,
                )
            )
            for spec in specs
        }

        async def run_job(
            record: RunRecord,
            rubric: QuestionRubric,
            spec: JudgeSpec,
            answer_digest: str,
        ) -> None:
            nonlocal completed_jobs
            started = time.monotonic()
            base = {
                "run_id": record.run_id,
                "question_id": record.question_id,
                "judge_name": spec.name,
                "judge_model": spec.model,
                "judge_fingerprint": judge_fingerprints[spec.name],
                "answer_sha256": answer_digest,
                "rubric_sha256": rubric_digest,
                "prompt_version": PROMPT_VERSION,
            }
            try:
                async with semaphore:
                    assessment = await clients[spec.name].grade(rubric, record.final_answer)
                result = {
                    **base,
                    "status": "ok",
                    "elapsed_seconds": time.monotonic() - started,
                    **assessment,
                }
                async with write_lock:
                    append_jsonl(paths.judge_results, result)
                    existing_ok[_resume_key(result)] = result
            except Exception as exc:  # Keep other questions running; surfaced in metrics/errors.
                error = {
                    **base,
                    "status": "error",
                    "elapsed_seconds": time.monotonic() - started,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                logger.error(
                    "Judge request failed run=%s question=%s judge=%s: %s",
                    record.run_id,
                    record.question_id,
                    spec.name,
                    exc,
                )
                async with write_lock:
                    append_jsonl(paths.judge_errors, error)
            finally:
                completed_jobs += 1
                if completed_jobs % 5 == 0 or completed_jobs == len(jobs):
                    logger.info("Judge progress: %d/%d", completed_jobs, len(jobs))

        tasks = [asyncio.create_task(run_job(*job)) for job in jobs]
        try:
            for task in asyncio.as_completed(tasks):
                await task
        except (KeyboardInterrupt, asyncio.CancelledError):
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.warning("Interrupted; completed judge results are durable. Resume with --resume.")
            raise

    # Re-read the append-only cache so resumed and newly completed votes share one path.
    relevant: dict[tuple[str, str, str, str, str, str, str], dict[str, Any]] = {}
    current_answers = {
        (record.run_id, record.question_id): _sha256_text(record.final_answer)
        for _, records in runs
        for record in records
        if record.completed
    }
    for result in read_jsonl(paths.judge_results):
        if result.get("status") != "ok":
            continue
        pair = (str(result.get("run_id")), str(result.get("question_id")))
        if pair not in current_answers:
            continue
        if result.get("answer_sha256") != current_answers[pair]:
            continue
        judge_name = str(result.get("judge_name", ""))
        if result.get("judge_fingerprint") != judge_fingerprints.get(judge_name):
            continue
        if result.get("rubric_sha256") != rubric_digest:
            continue
        if result.get("prompt_version") != PROMPT_VERSION:
            continue
        relevant[_resume_key(result)] = result

    all_check_rows: list[dict[str, Any]] = []
    all_question_rows: list[dict[str, Any]] = []
    judge_names = {spec.name for spec in specs}
    for _, records in runs:
        for record in records:
            answer_digest = _sha256_text(record.final_answer)
            question_judgments = [
                result
                for key, result in relevant.items()
                if key[0] == record.run_id
                and key[1] == record.question_id
                and key[2] in judge_names
                and key[4] == answer_digest
            ]
            check_rows, question_row = aggregate_question(
                rubric_by_id[record.question_id],
                record,
                question_judgments,
                expected_judges=len(specs),
                quorum=quorum,
            )
            all_check_rows.extend(check_rows)
            all_question_rows.append(question_row)

    metrics = compute_metrics(
        all_question_rows,
        all_check_rows,
        expected_questions_per_run=len(rubrics),
    )
    metrics["configuration"] = {
        "rubric_csv": str(Path(args.rubric_csv).resolve()),
        "rubric_sha256": rubric_digest,
        "prompt_version": PROMPT_VERSION,
        "judge_names": [spec.name for spec in specs],
        "judge_models": [spec.model for spec in specs],
        "quorum": quorum,
        "judge_concurrency": args.judge_concurrency,
        "allow_partial": args.allow_partial,
    }
    write_jsonl_atomic(paths.per_check, all_check_rows)
    write_jsonl_atomic(paths.per_question, all_question_rows)
    write_json_atomic(paths.metrics, metrics)

    evaluation_errors = sum(row["status"] != "scored" for row in all_question_rows)
    logger.info("Wrote evaluation outputs to %s", paths.root)
    if evaluation_errors:
        logger.warning(
            "%d question(s) have unresolved judge errors; rerun with --resume", evaluation_errors
        )
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fab_v2_eval",
        description="FAB v2-compatible public rubric evaluator (not the proprietary official grader)",
    )
    parser.add_argument(
        "--results",
        action="append",
        required=True,
        help="Run results.json/JSONL or run directory; repeat for independent runs",
    )
    parser.add_argument("--rubric-csv", default="data/public.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--resume", action="store_true")
    output_mode.add_argument("--overwrite", action="store_true")

    parser.add_argument(
        "--judge-config",
        help="JSON config for judges with independent model/base_url/api_key_env settings",
    )
    parser.add_argument("--judge-model", action="append", help="Judge model; repeat for a jury")
    parser.add_argument("--judge-base-url", help="Shared OpenAI-compatible base URL")
    parser.add_argument("--judge-api-key", help="Shared API key (prefer --judge-api-key-env)")
    parser.add_argument("--judge-api-key-env", default="FAB_V2_JUDGE_API_KEY")
    parser.add_argument("--judge-endpoint", default="/chat/completions")
    parser.add_argument("--judge-concurrency", type=int, default=6)
    parser.add_argument("--judge-timeout-seconds", type=float, default=180.0)
    parser.add_argument("--judge-max-retries", type=int, default=2)
    parser.add_argument("--judge-max-tokens", type=int, default=8192)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-json-mode", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--quorum", type=int, help="PASS/FAIL votes needed; default=floor(N/2)+1")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING"], default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.judge_concurrency < 1:
        parser.error("--judge-concurrency must be >= 1")
    if args.judge_max_retries < 0:
        parser.error("--judge-max-retries must be >= 0")
    if load_dotenv is not None:
        load_dotenv(dotenv_path=Path(".env"), override=False)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return asyncio.run(_evaluate(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
