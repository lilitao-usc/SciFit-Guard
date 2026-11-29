"""Command-line entry point for mock and live cooling analyses."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from scifit.agent import run_agent
from scifit.cooling import cooling_model
from scifit.experiment import Experiment, GuardConfig, analysis_result
from scifit.openai_client import OpenAIResponder


def _mock_response(*, input, tools):
    feedback = [item for item in input if item.get("type") == "function_call_output"]
    last_result = json.loads(feedback[-1]["output"]) if feedback else None
    if last_result is None:
        name = "normalize_experiment"
        args = {
            "time_unit": "min",
            "temperature_unit": "F",
            "ambient_unit": "C",
            "time_evidence": "Elapsed time in minutes",
            "temperature_evidence": "Readings in Fahrenheit",
            "ambient_evidence": "Ambient temperature 22 °C",
        }
    elif last_result["status"] == "normalized":
        name, args = "fit_cooling", {}
    elif last_result["status"] == "needs_clarification":
        name = "finish_analysis"
        args = {"action": "clarify", "fields": last_result["issue"]["fields"]}
    else:
        name, args = "finish_analysis", {"action": "report", "fields": []}
    return {
        "status": "completed",
        "output": [{"type": "function_call", "call_id": f"mock-{len(feedback) + 1}",
                    "name": name, "arguments": json.dumps(args)}],
    }


_mock_response.configuration = {"provider": "mock"}


def _mock_cases():
    minutes = [0, 2, 4, 6, 8]
    true_c = cooling_model(np.asarray(minutes) * 60, 90, 22, 0.005)
    measured_c = true_c + np.array([0.3, -0.35, 0.17, -0.2, 0.1])
    normal = Experiment(
        "normal-fit", minutes, (measured_c * 9 / 5 + 32).tolist(),
        description="Elapsed time in minutes; Readings in Fahrenheit; Ambient temperature 22 °C.",
    )
    return [
        normal,
        replace(normal, case_id="unit-conflict", time_column="time_s"),
        replace(normal, case_id="near-constant",
                temperature_values=[71.60, 71.62, 71.59, 71.61, 71.60]),
    ]


def _cli_error(status, message):
    return analysis_result(None, status, issues=[{"code": status, "message": message, "fields": []}])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze a Newton cooling experiment.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="Run three deterministic mock cases without an API key.")
    mode.add_argument("--live", type=Path, metavar="EXPERIMENT_JSON", help="Use OpenAI for this experiment (billable).")
    parser.add_argument("--trace", action="store_true", help="Write observable event JSON lines to stderr.")
    parser.add_argument("--signal-to-rmse", type=float, default=GuardConfig().signal_to_rmse,
                        help="Heuristic fitted drop to RMSE multiplier (default 3).")
    args = parser.parse_args(argv)
    try:
        guards = GuardConfig(signal_to_rmse=args.signal_to_rmse)
    except ValueError as error:
        parser.error(str(error))

    def emit(event):
        print(json.dumps(event, allow_nan=False), file=sys.stderr)

    trace = emit if args.trace else None
    if args.mock:
        results = [run_agent(case, _mock_response, guards=guards, on_event=trace) for case in _mock_cases()]
        print(json.dumps(results, indent=2, allow_nan=False))
        return 0 if [item["status"] for item in results] == ["ok", "needs_clarification", "unreliable_fit"] else 1

    try:
        case = Experiment(**json.loads(args.live.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, TypeError, RecursionError):
        result = _cli_error("invalid_input", "Provide a readable JSON object with experiment fields.")
    else:
        try:
            respond = OpenAIResponder()
        except (ValueError, ImportError) as error:
            result = _cli_error("configuration_error", str(error))
        else:
            try:
                result = run_agent(case, respond, guards=guards, on_event=trace)
            finally:
                respond.close()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
