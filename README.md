# SciFit-Guard

USC CSCI 596 · Scientific Computing & Visualization

[Evaluation](#evaluation) · [Architecture](#system-architecture) · [Reproduce the results](#installation--reproduction)

## Project Overview

**Can a tool-using LLM improve the interpretation of cooling experiment records while preserving reliable rate estimates?** SciFit-Guard pairs an LLM that interprets unit evidence with a Python pipeline that fits Newton’s law of cooling and returns a validated estimate or a clarification question. The final project compares this agent with a rule-based parser on the same records and scientific tools.

## Problem & Motivation

An optimizer can return a plausible curve even when a time column is mislabeled or the temperature barely changes. Confusing minutes and seconds changes the fitted rate by a factor of 60. SciFit-Guard checks the experimental record before fitting and checks the strength of the cooling signal before reporting the rate.

## System Architecture

The Python harness keeps observation arrays local and exchanges experiment metadata and tool feedback with the LLM through the OpenAI Responses API.

```mermaid
flowchart TD
    Record["Experiment record"] --> Harness["Python Agent Harness<br/>Tool validation, state, request budget"]
    Harness <-->|"Metadata, tool calls, feedback"| LLM["GPT-6.2 Sol<br/>OpenAI Responses API"]
    Harness <--> Normalize["normalize_experiment<br/>Unit evidence and conversion"]
    Harness <--> Fit["fit_cooling<br/>SciPy fit and reliability checks"]
    Harness --> Finish["finish_analysis<br/>Check reporting state"]
    Finish --> Output["Structured JSON<br/>Estimate, diagnostics, or clarification"]
```

## Scientific Computing Method

The model assumes a known, constant ambient temperature $T_{\mathrm{env}}$. SciPy’s bounded nonlinear least-squares solver estimates the initial temperature $T_0$ and the nonnegative cooling rate $k$.

$$
T(t) = T_{\mathrm{env}} + (T_0 - T_{\mathrm{env}})\exp(-kt)
$$

The fit uses seconds and degrees Celsius, so $k$ is reported in s⁻¹. Residuals are measured minus fitted temperature, and RMSE summarizes their magnitude in °C.

## Agent Workflow & Guardrails

1. **Normalize.** Verify unit declarations against field-specific evidence and check for missing or conflicting values. Validate observations before fitting and convert supported units to seconds and Celsius.
2. **Fit and diagnose.** Screen for near-constant observations, near-zero cooling, and weak cooling signals. The fitted drop must exceed a configurable multiple of RMSE, with a default multiplier of 3 as a heuristic. Residual checks flag unusual observations and retain every data point.
3. **Report or clarify.** Return the validated fit or a structured explanation of the blocking issue. Each tool call feeds back into the decision loop. The harness permits up to six model requests per case, and `--trace` reports tool actions and status changes.

## Scientific Computing Demo

A fixed-seed simulation used 21 observations, Gaussian measurement noise with a standard deviation of 0.5 °C, and a true rate of **0.005 s⁻¹**. The fit recovered **0.004999385 s⁻¹**, with **0.0123% relative error** and **0.4115 °C RMSE**. [Synthetic dataset](data/cooling_experiment.csv)

![Newton cooling fit with the true curve, measurements and fitted curve above and residuals below.](results/cooling_fit.png)

## Evaluation

### Benchmark design

The frozen benchmark contains **30 synthetic cases** generated with seed 596. It covers structured records, mixed units, natural-language notes, records requiring clarification, data-quality problems, and weak or absent cooling signals. The reference outcomes are 17 usable fits, five clarifications, four invalid inputs, and four unreliable fits.

The rule-based baseline reads explicit metadata, unit-bearing headers, and field-bound unit declarations. GPT-6.2 Sol at medium reasoning effort selects evidence and tool calls. Both methods use the same normalization, fitting, reliability checks, and result format. The evaluator keeps reference outcomes, reference units, and true rates separate from both methods.

The published comparison used the implementation preserved in Git commit **`534408f`**. One baseline run and three independently started live Agent runs used the same frozen protocol. The Agent therefore made **90 evaluations of the same 30 cases**, with fresh conversation state for each case.

### Metrics

| Metric | Definition |
| --- | --- |
| Status accuracy | Exact matches to the expected status across all 30 cases. |
| Unit interpretation accuracy | Exact matches for all three units (time, measurement, and ambient) across the 21 eligible `ok` or `unreliable_fit` cases. Missing outputs count as misses. |
| Task completion rate | A finite, nonnegative rate in s⁻¹ and RMSE in °C, returned with `ok`, across the 17 cases expected to yield a fit. |
| Relative rate error | Absolute rate error divided by the positive reference rate for each completed fit. The comparison pairs the same cases across methods. |
| False acceptance and clarification recall | An `ok` result among the eight invalid or unreliable cases, and a clarification among the five cases requiring one, respectively. |

![Both methods scored 27/30 on status, 18/21 on units, and 14/17 on completion. The figure shows correct status counts for all six scenarios and compares per-run time and estimated API cost.](results/evaluation_comparison.png)

### Execution time and API use

Elapsed time sums the wall time of the 30 cases in each run. The figure uses the mean across the three Agent runs. Costs are estimates from returned token usage under standard pricing. [GPT-6.2 Sol pricing](https://developers.openai.com/api/docs/models/gpt-6.2-sol)

| Run | Elapsed time (s) | API requests | Input tokens | Output tokens | Estimated cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.024 | 0 | 0 | 0 | $0.000000 |
| Agent 1 | 91.238 | 71 | 45,881 | 2,236 | $0.114122 |
| Agent 2 | 90.123 | 72 | 46,871 | 2,393 | $0.118207 |
| Agent 3 | 86.115 | 71 | 45,986 | 2,341 | $0.115382 |
| Agent total | 267.475 | 214 | 138,738 | 6,970 | $0.347711 |

The saved reports include per-case outcomes, tool actions, numerical estimates, and usage. [Baseline](results/baseline_evaluation.json) · [Agent 1](results/agent_evaluation_round_1.json) · [Agent 2](results/agent_evaluation_round_2.json) · [Agent 3](results/agent_evaluation_round_3.json) · [Paired analysis](results/agent_evaluation_analysis.json)

## Findings

- **Equal numerical results.** Both methods completed the same 14 fits. Their relative cooling-rate errors were identical case by case, with a mean of **0.5605%** and a median of **0.2903%**.
- **Matching final decisions.** The Agent's final status and unit output matched across all three runs on every case. Both methods rejected all eight invalid or unreliable inputs and requested clarification on all five cases that required it. The residual check flagged the outlier in `SF-003` and retained the observation.
- **Three unnecessary clarifications.** `SF-006`, `SF-012`, and `SF-021` gave the time unit through phrases about elapsed counter ticks, recorded durations, and clock entries. The shared validator did not accept these phrases as field-bound evidence, so both methods returned `missing_unit` before fitting.

## Limitations

The 30 records are synthetic, and the generator uses the same cooling law as the fitter. Performance on real laboratory records requires separate evidence. The shared validator constrained which unit evidence could reach the solver, so the experiment measures the complete pipeline under those rules.

Agreement on final outputs measures repeatability in these three runs. In round 2, `SF-008` required one extra tool call to correct its citation. Timing reflects this local environment and the API latency observed during the runs.

## Conclusion

Under the shared validation rules, the LLM provided no gain in task completion or fitted-rate accuracy. The rule-based parser reached the same coverage on this benchmark with less elapsed time and zero API cost.

## Current implementation and offline verification

An independent review identified two cases outside the benchmark. Both were verified through the baseline and the scripted Agent tool loop.

| Record | Frozen result | Current result |
| --- | --- | --- |
| A 90 °C sample followed by four readings at the 22 °C ambient temperature, spaced 60 s apart | `ok`, 0.268516 s⁻¹ | `unreliable_fit`. Only the first reading is outside the ambient tolerance (default ±0.05 °C), so the samples cannot resolve the rate. |
| A column labeled `elapsed_s` and a note reading “Data logger settings: Time in minutes.” | `ok`, 0.300 s⁻¹ for a curve generated at 0.005 s⁻¹ | `needs_clarification` with `unit_conflict`. The field-bound declaration after the note prefix conflicts with the header. |

All 83 offline tests passed on the revised implementation. An offline baseline replay matched the frozen scientific outputs and scores on all 30 cases. The live Agent results above are from the frozen implementation.

## Installation & Reproduction

Use Python 3.11. Run the commands from the repository root in PowerShell. On macOS or Linux, use `.venv/bin/python` as the virtual environment interpreter.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m scifit --mock --trace
.\.venv\Scripts\python.exe -m scifit.evaluate --method baseline | ConvertFrom-Json | Select-Object -ExpandProperty summary
.\.venv\Scripts\python.exe plot_evaluation.py
```

These commands run without API credentials. The mock demo and the earlier three-case live smoke test were separate checks. [Mock output](results/agent_mock.json) · [Live smoke-test summary](results/agent_live_summary.json)

### Reproduce the frozen comparison

From a clean checkout with the environment installed, replay the original baseline and display the verified protocol fingerprint.

```powershell
git switch --detach 534408fa515165edef9ad834000447900c5ffc01
$protocol = (Get-Content -Raw results/baseline_evaluation.json | ConvertFrom-Json).protocol.protocol_sha256
.\.venv\Scripts\python.exe -m scifit.evaluate --method baseline --expect-protocol $protocol | ConvertFrom-Json | Select-Object -ExpandProperty protocol
```

The frozen protocol SHA-256 is `14714f356ac3decc809af2a6099eac4786a3de5a304783d3dbbc2d74151b5cec`. It covers the seed, per-case request limit, generated cases and reference labels, evaluation and runtime source files (including scoring), and the contents of `requirements.txt`. Check installed package versions separately with `.\.venv\Scripts\python.exe -m pip freeze` against those pins. For a live repeat, also check the model and reasoning effort against each saved report’s `model_configuration`.

For a billable Agent repeat at the frozen commit, copy the example environment file to `.env` and set your API key. Nonempty shell variables take precedence. [Example environment](.env.example)

```powershell
$env:SCIFIT_OPENAI_MODEL = 'gpt-6.2-sol'
$env:SCIFIT_REASONING_EFFORT = 'medium'
.\.venv\Scripts\python.exe -m scifit.evaluate --method agent --expect-protocol $protocol --output results/agent_replay_1.json
```

Run each repeat as a separate invocation with a fresh output path. The CLI caps each case at six requests and saves partial results on provider access, quota, rate-limit, or connection errors. Use `git switch -` to return to your previous checkout.
