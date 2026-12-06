# Fin-Harness

这个仓库把金融 Agent 的作答和评分分开：

| 目录 | 用途 | 入口 |
| --- | --- | --- |
| [`fab_v2_eval/`](fab_v2_eval/) | 用 rubric 对已有的 rollout 答案评分，输出逐题和汇总分数 | `python -m fab_v2_eval` |
| [`finance_agent/`](finance_agent/) | 让模型调用工具并提交答案，保存 rollout 轨迹和 `results.json` | `python -m finance_agent.run_agent` |

## 安装

用 Python 3.12 或以上版本（已在 3.14 验证），在仓库根目录执行：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

在本地 `.env` 中填写相应的 API 配置。示例使用已在 `model-library`
注册的 `openai/gpt-4.1-mini-2025-04-14`；选择其他模型时，需要按对应服务商配置作答凭证。
如果使用自有端点，请额外设置 `CUSTOM_ENDPOINT` 和 `CUSTOM_API_KEY`。
端点须支持所选提供商的 API 及工具调用（例如用 `openai/` 时需兼容
OpenAI Responses API）。
不提交 `.env`、凭证、真实评测题库或运行日志。

## 1. Rollout：让模型作答

从仓库根目录执行。下面使用一道不依赖外部行情和搜索服务的演示题；
只需配置作答模型的凭证，不需要额外的搜索工具凭证。

```sh
python -m finance_agent.run_agent \
  --model openai/gpt-4.1-mini-2025-04-14 \
  --question-jsonl examples/questions.jsonl \
  --tools calculator \
  --log-dir logs/demo \
  --parallelism 1 \
  --max-turns 8 \
  --max-tokens 2048
```

实际评测时，把 `examples/questions.jsonl` 换成你的题库。每行包含 `query`
（也接受 `question`），建议附 `question_id`，可选 `query_date`。
也可以用 `--question-file` 传入一行一题的 TXT。Rubric 不会随题面传给作答模型。
如需搜索，可在 `--tools` 后加入 `web_search parse_html_page retrieve_information`，
并配置 `TAVILY_API_KEY`。如需 `edgar_search` 或 `price_history`，还需配置
`SEC_EDGAR_API_KEY` 或 `PRICING_DATA_API_KEY`。输出路径以终端打印的
`Results saved to:` 为准。

## 2. 评分：对 rollout 结果打分

在 `.env` 填写 `FAB_V2_JUDGE_BASE_URL`、`FAB_V2_JUDGE_API_KEY`，
以及 judge 服务支持的模型（`FAB_V2_JUDGE_MODELS`）。然后把下面的
`/path/to/results.json` 换成上一条命令打印的结果路径：

```sh
python -m fab_v2_eval \
  --results /path/to/results.json \
  --rubric-csv examples/rubrics.csv \
  --output-dir eval_results/demo \
  --judge-concurrency 2
```

对真实题库评分时使用和题目匹配的 rubric CSV；至少包含 `Question`、
`Question Type`、`Expert time (mins)` 和 `Rubric`。建议保留
`Question ID` 来匹配 rollout 的题号。`Rubric` 单元格是 JSON 数组，
每项用 `criteria` 表示评分文本，可用 `modifiers.severity` 配置权重。
主要输出为 `metrics.json`（汇总）、`per_question.jsonl`（逐题）
和 `per_check.jsonl`（逐评分项）。中断后可用同一命令加 `--resume` 继续。

这是基于公开披露重建的 FAB v2 **兼容评分**，不是官方 leaderboard 评分器。
更多配置见 [评分说明](fab_v2_eval/README.md) 和
[rollout 的逐题日期说明](finance_agent/QUERY_DATES.md)。

## 3. 预测题评分：过程 60 分 + 结果 40 分

历史预测题使用独立的 [预测评分脚本](scripts/grade_forecast_extensions.py)，
输入是 rollout 的 `results.json` 和与之 **逐题匹配的预测 Rubric JSONL**，
不是上面的 FAB v2 Rubric CSV。它支持 v3/v3.1 评分协议，包括每题
20 个独立过程项（每项 0 或 3 分）的 atomic20 版本。

Judge 根据截止日期前的证据评估研究过程，并从答案提取预测值；
脚本不会把事后真实值发给 Judge，而是在本地按 Rubric 计算预测结果分。
作答时只提供题目 JSONL，不传入评分 Rubric。

先核对两份输入是否匹配（此命令不调用 Judge）：

```sh
python scripts/grade_forecast_extensions.py \
  --results /path/to/results.json \
  --rubric-jsonl /path/to/forecast.evaluation.atomic20.jsonl \
  --validate-only
```

在本地 `.env` 或当前 shell 设置 `JUDGE_API_KEY`，然后运行：

```sh
python scripts/grade_forecast_extensions.py \
  --results /path/to/results.json \
  --rubric-jsonl /path/to/forecast.evaluation.atomic20.jsonl \
  --output-dir eval_results/forecast_atomic20 \
  --judge-base-url https://api.example.com/v1 \
  --judge-api-key-env JUDGE_API_KEY \
  --judge-model YOUR_JUDGE_MODEL \
  --concurrency 10 \
  --judge-max-tokens 30000 \
  --timeout 240 \
  --retries 2
```

请替换接口和模型示例值，并指定一个尚不存在的输出目录。
`per_question.jsonl` 包含过程项分数和判分理由、预测项分数及总分；
`metrics.json` 包含逐题平均分与评分状态计数。真实预测题库和 Rubric 不随代码发布。

Rollout 代码基于 [Vals AI 的 Finance Agent Benchmark](https://github.com/vals-ai/finance-agent-v2)，
保留其 [MIT 许可证](LICENSE)。
