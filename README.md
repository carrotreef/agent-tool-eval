# Agent Tool Eval

Offline regression evaluation for tool-calling agents. Compare a candidate trace
against a labeled test set and an optional baseline before shipping a change.
Separates the model's proposal, the actual dispatch, and the resulting evidence:
a correct-looking result does not excuse an incorrect tool call.

[中文快速上手](#中文快速上手)

## Quick start

Requires Python 3.10+, standard library only.

```bash
python -m agent_tool_eval examples/p2-replay/cases.jsonl examples/p2-replay/repaired.jsonl --baseline examples/p2-replay/rules.jsonl --format markdown
python -m unittest discover -s tests -v
```

Save a machine-readable report by omitting `--format markdown` and redirecting
stdout to a file. To gate a release, add thresholds:

```bash
python -m agent_tool_eval examples/p2-replay/cases.jsonl examples/p2-replay/repaired.jsonl --min-strict-rate 0.9 --max-wrong-dispatch 1
```

This command returns 1 because 3 wrong dispatches exceed the allowed maximum,
despite strict accuracy above 90%. Exit codes: 0 = valid report and gate passed,
1 = valid report and gate failed, 2 = invalid/incomplete input (no partial report).
Without thresholds the command reports metrics, not a quality verdict.

Optional installation: `python -m pip install .`; then use the
`agent-tool-eval` command instead of `python -m agent_tool_eval`.

## Trace contract

Use UTF-8 JSON Lines with one object per line, unique opaque IDs, and identical
ID coverage in gold and candidate files. Each trace describes one call or one
explicit refusal; a multi-step trajectory is out of scope for this contract.

Gold case:
```json
{"id":"case-1","expected":{"kind":"call","tool":"lookup","arguments":{"cap":59}},"outcome":{"status":"found","evidence":[["item-1",59]]},"tags":["budget"]}
```

Actual trace:
```json
{"id":"case-1","proposal":{"kind":"call","tool":"lookup","arguments":{"cap":60}},"dispatched":{"kind":"call","tool":"lookup","arguments":{"cap":60}},"outcome":{"status":"found","evidence":[["item-1",59]]},"latency_ms":12.5}
```

This case has matching evidence but fails strict evaluation and counts as a
wrong dispatch. Use `{"kind":"refuse"}` for a deliberate refusal, `null` for
a missing/malformed proposal (or retain arbitrary invalid JSON in proposal),
and `null` for no actual dispatch. Export **observed** dispatch and outcome
from the runtime, not a copy inferred from expectations. Gold expected refusal
implies no dispatch. Tags are optional stable ASCII labels for slices.

The evaluator compares canonical JSON structures, including argument types,
array order and evidence. It measures the generic action contract; domain/tool
schema validation belongs in the runner. Distinguish proposal validity, correct
decision/tool, exact proposal, correct dispatch, correct outcome and strict
(all three exact proposal, dispatch and outcome). Non-exclusive errors show
invalid proposal, false refusal, failure to refuse, wrong tool/arguments,
wrong or missing dispatch, proposal/dispatch mismatch and wrong outcome.
Optional latency is summarized as sample count, mean, median and
nearest-rank p95. Reports omit raw arguments, evidence and prompts; use opaque
IDs/tags rather than personal information. The tool reads files locally; it
never calls a model. This is exact-match, single-decision regression testing,
not semantic answer grading or a proof of deployment safety.

A baseline must cover the same cases. Comparison reports paired strict fixes,
regressions, strict-rate delta and wrong-dispatch delta. Groups are defined by
case tags, which may overlap.

## Repeated runs and paired confidence intervals

Declare the evaluation budget **before** running the agent. Record each independent
trial exactly once, with `"trial":1` through `K` added to candidate (and baseline)
trace rows. Do not add a trial field to gold cases. For example, the included
three-case, three-trial synthetic fixture deliberately contains intermittent
failures:

```bash
python -m agent_tool_eval examples/repeated/cases.jsonl examples/repeated/candidate.jsonl --baseline examples/repeated/baseline.jsonl --trials 3 --format markdown
```

The evaluator requires complete case × trial coverage for both versions.
Duplicates, missing IDs/trials, extra runs, non-integer trial indices and
undeclared multi-run input fail with exit 2; no partial report is emitted.
Include all failed attempts (including timeouts) and do not substitute a retry
for a failed trial. The tool validates the grid, not independence or execution
history; the runner must preserve those properties. Candidate and baseline
trial numbers should correspond to the same predeclared settings or seeds.

With equal K runs per case:

- **Pass@1 (empirical):** mean per-case success fraction, equivalent to the
  probability that one uniformly sampled recorded trial is strictly correct.
  Trial 1's observed strict rate is reported separately.
- **K-all-correct rate:** fraction of cases for which **every** one of the K
  trials was strictly correct. This is not pass@K (at least one success).
- **Paired win/loss/tie:** compare the candidate and baseline strict counts
  for each case (win if higher, loss if lower, tie otherwise). Also report
  individual trial pair win/loss/tie in repeated mode.
- **Strict-delta CI:** deterministic 95% paired case-cluster percentile
  bootstrap (default 2,000 resamples, seed 42, nearest-rank empirical
  quantiles). Resample whole case IDs with all runs together, keeping
  candidate and baseline paired; independent case clusters are assumed.
  The CI is descriptive, especially for a tiny test set. Adjust
  `--bootstrap-samples` (100–10,000) and `--bootstrap-seed` for repeatability.

The synthetic demonstration has candidate and baseline pass@1 = 4/9, but
all-three-correct rates 0/3 and 1/3. Paired case outcomes are 1 win, 1 loss,
1 tie; the 95% bootstrap interval is [-33.3, +33.3] percentage points.
These illustrative records are hand-generated, not measured model runs.

Use `--min-all-correct-rate 0.5` to gate the repeated-run stability; on this
fixture the CLI returns 1 even though coverage is complete. The existing
`--min-strict-rate` uses the pooled trial strict rate in repeat mode;
`--max-wrong-dispatch` limits the total number of wrong dispatches across trials.
For CI jobs the default JSON report preserves per-case counts, trial labels,
paired outcomes and interval metadata. Existing single-run callers do not need
`--trials`; their original schema and result fields remain supported, and
paired counts/interval are additional report fields.

An optional trace field `"execution_error":"timeout"`, `"tool_error"`, or
`"omission"` records a failure observed by the runner. A tool error requires
a dispatched call; omission requires no dispatch. Operational failures are
counted separately and never pass strict evaluation, even if evidence happens
to match. If this field is absent, the evaluator does not infer it from text.

## Worked example

The bundled example converts 48 synthetic shopping cases and four arms from
an earlier [P2 tool-call experiment](https://github.com/carrotreef/ai-algorithms-infra-portfolio/tree/main/commerce-agent/p2).
The earlier study used saved real local LLM calls alongside deterministic rules.
This project **replays saved records**; it does not rerun the model.

| Arm | Strict | Wrong dispatch |
|---|---:|---:|
| Rules | 42/48 | 1 |
| Direct | 23/48 | 24 |
| Repaired | 44/48 | 3 |
| Redacted diagnostic | 25/48 | 21 |

The repaired arm fixes three earlier failures and introduces one new failure.
The +4.2 percentage-point strict-rate gain accompanies two extra wrong
dispatches. A wrong-dispatch gate catches that trade-off. The example is small
and not a general benchmark. See [provenance](PROVENANCE.md).

## 中文快速上手

**Agent Tool Eval** 把工具调用测试接入开发流程：导出标准答案、模型提议、
实际执行调用和结果证据，离线计算准确率、错误类型、失败样本和时延。
比较新旧版本时按相同样本配对，避免只看最终答案，忽略错调用。

```bash
python -m agent_tool_eval examples/p2-replay/cases.jsonl examples/p2-replay/repaired.jsonl --baseline examples/p2-replay/rules.jsonl --format markdown
```

- JSONL 格式可供 Python / MCP / LangGraph 等系统导出的单次决策日志使用。
- 严格通过要求提议、真实分发和结果完全匹配；错分发单独统计。
- 用 `--min-strict-rate` 与 `--max-wrong-dispatch` 接入 CI。
- 样本缺失、重复 ID 或非法记录时退出 2，不输出误导性的部分报告。
- 不需要 API Key、GPU 或真实业务数据。示例为虚构商品请求的历史评测回放。
- 使用 `--trials K` 声明每个样本固定运行 K 次，完整记录成功与失败；提供经验 pass@1、首轮通过率、K 次全对率，以及成对 bootstrap 区间。
- `--min-all-correct-rate` 可将多次稳定性作为 CI 门禁。重复/缺失 trial 直接拒绝；重试不能替换失败样本。
