# Per-question dates

For Frontier Finance, pass the original benchmark JSONL or a sampled subset:

```sh
./.venv/bin/python -m finance_agent.run_agent \
  --model alibaba/qwen3.5-9b \
  --question-jsonl /path/to/questions.jsonl \
  --parallelism 2 --max-turns 50 --max-tokens 32000
```

Each object must contain a nonempty `query` (or `question`). An optional
`query_date` in strict `YYYY-MM-DD` format sets both the system prompt's as-of
date and the instance-level upper bound for web search, EDGAR search, and price
history. Tool schemas shown to the actor are adjusted to the same date.
Invalid or null explicit dates fail before any rollout is launched.

`question_id` may specify a stable `qNNN` ID. Otherwise it is derived from the
JSONL source line. Benchmark `query_id` and `source_line` are kept as result
metadata, not included in the actor input. Rubrics and reference answers are
never passed as part of the question prompt. The sampler retains original
source-line-based IDs, so a 40-question subset can contain e.g. q007 and q218
instead of being renumbered q001..q040.

`--question-file` also recognizes the `.jsonl` suffix in normal batch mode.
The existing TXT formats (one question per line or `qNNN<TAB>question`) remain
supported. `--query-date YYYY-MM-DD` sets the date for TXT/direct questions and
acts as the fallback for JSONL objects without a date; an object's own date wins.
Without either date, the existing default remains 2026-03-01.

No global constants are mutated at runtime. Each question gets a separate
Parameters object, system prompt, tool schema and cutoff, preventing dates from
leaking between concurrent rollouts. Existing tools and LLM behavior otherwise
remain unchanged. This does not add publication-date verification to retrieved
HTML: live pages may still contain later updates even when search is date-bounded.

