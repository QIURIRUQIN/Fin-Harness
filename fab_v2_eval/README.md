# FAB v2-compatible evaluator

This module reconstructs the scoring protocol disclosed for the public FAB v2
rubrics. It is **not** Vals' unpublished `finance_agent_v2_operator`, so its
scores must be labelled *FAB v2-compatible public scores*, not official
leaderboard scores.

Implemented behavior:

- async OpenAI-compatible LLM judge requests with global concurrency control;
- one request per question/judge, with a verdict for every rubric check;
- one or more judges and configurable majority quorum;
- severity-weighted partial credit;
- `must_pass`/dealbreaker gating;
- strict All-Pass scoring;
- automatic zero for failed, timed-out, or empty-answer rollouts;
- per-category, per-run, and multi-run mean/SEM reports;
- append-only judge cache and `--resume` after interruption;
- audit artifacts containing individual votes and consensus decisions.

## One judge or several judges on one endpoint

Run from the repository root. Prefer an environment variable over a literal API
key so the secret is not saved in shell history.

```bash
export FAB_V2_JUDGE_API_KEY="your-key"

./.venv/bin/python -m fab_v2_eval \
  --results "/absolute/path/to/a/run/results.json" \
  --rubric-csv "examples/rubrics.csv" \
  --output-dir "eval_results/my-run" \
  --judge-base-url "https://api.example.com/v1" \
  --judge-api-key-env FAB_V2_JUDGE_API_KEY \
  --judge-model "deepseek-v4-pro-0813" \
  --judge-concurrency 8 \
  --judge-timeout-seconds 240 \
  --judge-max-retries 2 \
  --overwrite
```

Repeat `--judge-model` to create a jury sharing the endpoint and key:

```bash
  --judge-model "gpt-5.4" \
  --judge-model "gemini-3.1-pro" \
  --judge-model "claude-sonnet-4.6"
```

The default quorum is `floor(number_of_judges / 2) + 1`.

`--judge-api-key YOUR_KEY` is supported, but the environment-variable interface
is safer. `FAB_V2_JUDGE_BASE_URL`, `FAB_V2_JUDGE_API_KEY`, and a comma-separated
`FAB_V2_JUDGE_MODELS` can also supply the shared settings.

## Judges with different providers

Copy `fab_v2_eval/judges.example.json`, then set one `base_url`, `model`, and
`api_key_env` for each judge. Do not store literal keys in a committed file.

```bash
./.venv/bin/python -m fab_v2_eval \
  --results "/absolute/path/to/run/results.json" \
  --rubric-csv "examples/rubrics.csv" \
  --output-dir "eval_results/official-like-jury" \
  --judge-config "fab_v2_eval/judges.local.json" \
  --judge-concurrency 6 \
  --overwrite
```

The config also accepts optional `endpoint` and `extra_body` fields.

## Three rollout runs

Each `--results` is treated as an independent run. Repeat the argument to obtain
the mean-of-runs and SEM used by the published methodology:

```bash
  --results "/path/to/run-1/results.json" \
  --results "/path/to/run-2/results.json" \
  --results "/path/to/run-3/results.json"
```

The input may be a `results.json`, a JSONL file using the same fields, or a run
directory containing `results.json`. A directory containing immediate
`qXXX/result.json` files is also supported; in that mode `q001` maps to row 1 of
the rubric CSV.

By default, every run must contain every question in the supplied rubric CSV.
The example CSV contains one synthetic demo question; provide your own CSV for
the public benchmark. Use
`--allow-partial` only when intentionally scoring a diagnostic subset. Partial
runs are excluded from multi-run leaderboard-style aggregation.

## Resume

Every successful judge response is appended and fsynced immediately. After an
interruption, use the identical command with `--resume` instead of `--overwrite`:

```bash
  --output-dir "eval_results/my-run" \
  --resume
```

Cached votes are reused only when the run, question, answer hash, rubric hash,
judge configuration fingerprint, and prompt version all match. Failed judge
calls are retried on the next resume.

## Outputs

- `judge_results.jsonl`: successful raw judge responses and parsed check votes;
- `judge_errors.jsonl`: API, timeout, or schema errors;
- `per_check.jsonl`: individual votes and final consensus per rubric check;
- `per_question.jsonl`: gated weighted score and All-Pass result per question;
- `metrics.json`: run/category scores, execution metrics, jury agreement, and
  multi-run mean/SEM.

An unresolved jury quorum is an evaluation error, not a model failure. The
command exits with status 2 and can be resumed after the judge service recovers.
