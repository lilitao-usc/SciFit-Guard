"""Evaluate the rule-based baseline or the live agent against fixed references."""

import argparse
import json
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

from scifit.agent import run_agent
from scifit.baseline import run_baseline
from scifit.evaluation_dataset import SEED, build_dataset
from scifit.openai_client import OpenAIResponder


MAX_ITERATIONS = 6
_INVALID_OR_UNRELIABLE = {"invalid_input", "unreliable_fit"}
_TOKEN_KEYS = (
    "input_tokens", "output_tokens", "total_tokens", "cached_input_tokens",
    "cache_write_tokens", "cache_write_12h_tokens", "reasoning_tokens",
)
_SOL_RATES = {
    "input": 2.0, "cached_input": 0.10, "cache_write_30m": 2.50, "cache_write_12h": 5.0, "output": 10.0,
}
_PRICING_URL = "https://developers.openai.com/api/docs/models/gpt-6.2-sol"


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def protocol(cases):
    """Fingerprint observations, labels, logic and dependency pins before running either method."""
    source_files = (
        "agent.py", "baseline.py", "cooling.py", "evaluate.py", "evaluation_dataset.py",
        "experiment.py", "openai_client.py", "units.py",
    )
    module_dir = Path(__file__).resolve().parent
    sources = {name: (module_dir / name).read_text(encoding="utf-8") for name in source_files}
    sources["requirements.txt"] = (module_dir.parent / "requirements.txt").read_text(encoding="utf-8")
    version = {
        "seed": SEED,
        "max_iterations": MAX_ITERATIONS,
        "dataset_sha256": _digest([asdict(case) for case in cases]),
        "implementation_sha256": _digest(sources),
    }
    return {**version, "protocol_sha256": _digest(version)}


def _finite_nonnegative(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def score_case(reference, result):
    """Score one structured result. None marks an inapplicable per-case metric."""
    actual = result["status"]
    expected = reference.expected_status
    unit_applicable = expected in ("ok", "unreliable_fit") and all(reference.expected_units.values())
    estimate = (result["estimate"] or {}).get("cooling_rate") or {}
    rmse = (result["metrics"] or {}).get("rmse") or {}
    usable = (
        actual == "ok" and estimate.get("unit") == "s^-1" and _finite_nonnegative(estimate.get("value"))
        and rmse.get("unit") == "°C" and _finite_nonnegative(rmse.get("value"))
    )
    rate_applicable = expected == "ok" and reference.true_rate_s_inv is not None and reference.true_rate_s_inv > 0
    return {
        "status_correct": actual == expected,
        "units_correct": result["interpreted_units"] == reference.expected_units if unit_applicable else None,
        "fit_completed": usable if expected == "ok" else None,
        "rate_error_applicable": rate_applicable,
        "relative_rate_error": (
            abs(estimate["value"] - reference.true_rate_s_inv) / reference.true_rate_s_inv
            if rate_applicable and usable else None
        ),
        "false_acceptance": actual == "ok" if expected in _INVALID_OR_UNRELIABLE else None,
        "clarification_detected": actual == "needs_clarification" if expected == "needs_clarification" else None,
    }


def _request_cost(model, tier, usage):
    if model != "gpt-6.2-sol" or tier not in (None, "default", "standard"):
        return None
    inputs, output = usage.get("input_tokens"), usage.get("output_tokens")
    if inputs is None or output is None or inputs > 272_000:
        return None
    cached = usage.get("cached_input_tokens", 0)
    writes = usage.get("cache_write_tokens", 0)
    writes_12h = usage.get("cache_write_12h_tokens", 0)
    if cached + writes > inputs or writes_12h > writes:
        return None
    rates = _SOL_RATES
    return (
        (inputs - cached - writes) * rates["input"] + cached * rates["cached_input"]
        + (writes - writes_12h) * rates["cache_write_30m"] + writes_12h * rates["cache_write_12h"]
        + output * rates["output"]
    ) / 1e6


def _telemetry(events, requests, configuration):
    responses = [event for event in events if event["event"] == "model_response"]
    with_usage = [event for event in responses if {"input_tokens", "output_tokens"} <= event["usage"].keys()]
    amounts = [
        _request_cost(event["model"] or configuration.get("model"), event["service_tier"], event["usage"])
        for event in with_usage
    ]
    known_costs = [amount for amount in amounts if amount is not None]
    return {
        "api_requests": requests,
        "requests_with_usage": len(with_usage),
        "priced_requests": len(known_costs),
        "token_usage": {key: sum(event["usage"].get(key, 0) for event in with_usage) for key in _TOKEN_KEYS},
        "estimated_cost_usd": round(sum(known_costs), 9) if known_costs or not requests else None,
    }


def _rate(rows, key):
    values = [row["scores"][key] for row in rows if row["scores"][key] is not None]
    numerator = sum(values)
    return {"numerator": numerator, "denominator": len(values),
            "value": numerator / len(values) if values else None}


def _summarize(rows):
    errors = [row["scores"]["relative_rate_error"] for row in rows if row["scores"]["relative_rate_error"] is not None]
    times = [row["elapsed_seconds"] for row in rows]
    costs = [row["estimated_cost_usd"] for row in rows if row["estimated_cost_usd"] is not None]
    return {
        "status_accuracy": _rate(rows, "status_correct"),
        "unit_interpretation_accuracy": _rate(rows, "units_correct"),
        "task_completion_rate": _rate(rows, "fit_completed"),
        "false_acceptance_rate": _rate(rows, "false_acceptance"),
        "clarification_recall": _rate(rows, "clarification_detected"),
        "cooling_rate_relative_error": {
            "mean": fmean(errors) if errors else None, "median": median(errors) if errors else None,
            "scored_estimates": len(errors),
            "eligible_cases": sum(row["scores"]["rate_error_applicable"] for row in rows),
        },
        "elapsed_seconds": {"total": sum(times), "median": median(times) if times else None},
        "api_requests": sum(row["api_requests"] for row in rows),
        "requests_with_usage": sum(row["requests_with_usage"] for row in rows),
        "priced_requests": sum(row["priced_requests"] for row in rows),
        "token_usage": {key: sum(row["token_usage"][key] for row in rows) for key in _TOKEN_KEYS},
        "estimated_cost_usd": round(sum(costs), 9) if costs else None,
    }


def run_evaluation(cases, *, respond=None, on_case=None):
    """Give each method a fresh copy of only the raw Experiment, then score its result."""
    cases = list(cases)
    configuration = getattr(respond, "configuration", {})
    configuration = {key: configuration[key] for key in ("provider", "model", "reasoning_effort") if key in configuration}
    version = protocol(cases)
    rows = []
    stopped = None
    for reference in cases:
        experiment = deepcopy(reference.experiment)
        events = []
        requests = 0

        def counted_response(*, input, tools):
            nonlocal requests
            requests += 1
            return respond(input=input, tools=tools)

        counted_response.configuration = configuration
        started = perf_counter()
        try:
            result = (
                run_baseline(experiment) if respond is None else
                run_agent(experiment, counted_response, max_iterations=MAX_ITERATIONS, on_event=events.append)
            )
        except KeyboardInterrupt:
            stopped = "interrupted"
            break
        elapsed = perf_counter() - started
        tool_calls = [
            {"tool": event["tool"], "status": event["status"], "issue_code": (event["issue"] or {}).get("code")}
            for event in events if event["event"] == "tool_call"
        ]
        api_errors = [
            {key: event[key] for key in ("iteration", "status", "http_status", "error_code")}
            for event in events if event["event"] == "model_error"
        ]
        row = {
            "case_id": experiment.case_id,
            "category": reference.category,
            "expected_status": reference.expected_status,
            "actual_status": result["status"],
            "expected_units": reference.expected_units,
            "true_rate_s_inv": reference.true_rate_s_inv,
            "elapsed_seconds": elapsed,
            "tool_calls": tool_calls,
            "api_errors": api_errors,
            "result": result,
            "scores": score_case(reference, result),
            **_telemetry(events, requests, configuration),
        }
        rows.append(row)
        if on_case is not None:
            on_case(row)
        if any(error["http_status"] in (401, 402, 403, 404, 429) or error["error_code"] in
               {"billing_hard_limit_reached", "insufficient_quota", "model_not_found", "connection_error"}
               for error in api_errors):
            stopped = "api_access_or_connection_error"
            break

    return {
        "method": "baseline" if respond is None else "agent",
        "model_configuration": configuration,
        "protocol": version,
        "pricing": {"source": _PRICING_URL, "standard_usd_per_million_tokens": _SOL_RATES},
        "planned_cases": len(cases),
        "evaluated_cases": len(rows),
        "stop_reason": stopped,
        "summary": _summarize(rows),
        "category_counts": dict(Counter(row["category"] for row in rows)),
        "expected_status_counts": dict(Counter(row["expected_status"] for row in rows)),
        "actual_status_counts": dict(Counter(row["actual_status"] for row in rows)),
        "cases": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("baseline", "agent"), default="baseline",
                        help="baseline runs locally; agent uses the billable API")
    parser.add_argument("--output", type=Path, help="write a new JSON report at this path")
    parser.add_argument("--expect-protocol", help="require the protocol SHA-256 saved with a prior run")
    args = parser.parse_args(argv)
    cases = build_dataset()
    version = protocol(cases)
    if args.expect_protocol and args.expect_protocol != version["protocol_sha256"]:
        parser.error(f"Protocol mismatch. Current SHA-256 is {version['protocol_sha256']}.")
    if args.method == "agent" and args.output is None:
        parser.error("--output is required for a live report.")

    def progress(row):
        print(f"{row['case_id']} {row['actual_status']} ({row['api_requests']} API requests)", file=sys.stderr)

    responder = None
    try:
        if args.method == "agent":
            responder = OpenAIResponder()
        if args.output is None:
            report = run_evaluation(cases)
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            with args.output.open("x", encoding="utf-8") as target:
                report = run_evaluation(cases, respond=responder, on_case=progress if responder else None)
                json.dump(report, target, indent=2, allow_nan=False)
                target.write("\n")
            print(f"{report['evaluated_cases']}/{report['planned_cases']} cases written to {args.output}.")
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    finally:
        if responder is not None:
            responder.close()
    return 1 if report["stop_reason"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
