# SciFit-Guard

USC CSCI 596 · Scientific Computing & Visualization

[Preliminary results](#preliminary-results) · [Architecture](#system-architecture) · [Run locally](#installation--usage)

## Project Overview

**Can a tool-using LLM interpret cooling experiment records and estimate a reliable cooling rate?** SciFit-Guard pairs an LLM that interprets unit evidence with a Python pipeline that fits Newton’s law of cooling, checks whether the data support an estimate, and returns a structured report or a clarification question.

## Problem & Motivation

An optimizer can return a plausible curve even when a time column is mislabeled or the temperature barely changes. Confusing minutes and seconds changes the fitted rate by a factor of 60. SciFit-Guard checks the experimental record before fitting and checks the strength of the cooling signal before reporting the rate.

## Preliminary Results

**Scientific computing demo.** A fixed-seed simulation used 21 observations, Gaussian measurement noise with a standard deviation of 0.5 °C, and a true rate of **0.005 s⁻¹**. SciPy estimated **0.004999385 s⁻¹**, with **0.0123% relative error** and **0.4115 °C RMSE**. [Synthetic dataset](data/cooling_experiment.csv)

**Simulated Agent.** Scripted responses exercised the Python tool loop on three fixtures. Each fixture returned its expected status offline. [Mock output](results/agent_mock.json)

**Live LLM.** One run of GPT-6.2 Sol at medium reasoning effort on the same three fixtures matched the mock run’s tool order, state transitions, and result JSON in all three cases.

| Case | Observed status | Result |
| --- | --- | --- |
| Normal fit | `ok` | Parsed minutes, Fahrenheit measurements, and Celsius ambient temperature. Estimated **0.005032582 s⁻¹**, with **0.2112 °C RMSE**. |
| Unit conflict | `needs_clarification` | Found disagreement between the time header and the description and requested the time unit. |
| Near-constant data | `unreliable_fit` | Observed a **0.0167 °C** temperature span, below the configured **0.05 °C** threshold. The rate was left unset. |

These are smoke tests on synthetic fixtures, with one live run per case. [Live results and tool sequences](results/agent_live_summary.json)

![Fit of the synthetic cooling experiment. The fitted and true curves nearly overlap. The lower panel shows residuals around zero.](results/cooling_fit.png)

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

## Installation & Usage

Use Python 3.11 and run these commands from the repository root in PowerShell. On macOS or Linux, use `.venv/bin/python` as the virtual environment interpreter.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m scifit --mock --trace
.\.venv\Scripts\python.exe -m pytest -q
```

The simulation, mock Agent, and automated tests run locally without credentials. The demo regenerates the CSV and plot with NumPy seed 42. Direct dependencies are pinned to the tested versions.

For a billable live run, copy [.env.example](.env.example) to `.env` and set `OPENAI_API_KEY`. Nonempty shell variables take precedence. Save an experiment as `experiment.json` in this format. Time values are elapsed since the start of the experiment.

```json
{
  "case_id": "example",
  "time_values": [0, 1, 2, 3],
  "temperature_values": [90, 72, 59, 49],
  "time_unit": "min",
  "temperature_unit": "C",
  "ambient_value": 22,
  "ambient_unit": "C"
}
```

```powershell
.\.venv\Scripts\python.exe -m scifit --live experiment.json --trace
```

## Planned Evaluation

Compare the LLM Agent with a rule-based Python baseline on clean, noisy, ambiguous, and inconsistent synthetic records. Both methods will receive the same inputs and use the same conversion, fitting, validation, and reporting pipeline. The benchmark will measure unit interpretation accuracy, relative error against known cooling rates, ambiguity detection, and task completion. Parameter error will be reported alongside completion rates so abstentions stay visible.
