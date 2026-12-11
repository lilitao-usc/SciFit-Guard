import json
import re
from collections import Counter
from dataclasses import replace

import pytest

from scifit.baseline import run_baseline
from scifit.evaluate import main, protocol, run_evaluation, score_case
from scifit.evaluation_dataset import build_dataset
from scifit.openai_client import ModelRequestError


def test_dataset_is_frozen_and_has_opaque_ids():
    cases = build_dataset()
    assert cases == build_dataset()
    assert protocol(cases)["dataset_sha256"] == "c9712dbd6a45407634d8a88702f643db7a48049d7f86b0eef5029e670057ffb4"
    ids = [case.experiment.case_id for case in cases]
    assert len(set(ids)) == len(ids) == 30
    assert all(re.fullmatch(r"SF-\d{3}", identifier) for identifier in ids)
    assert Counter(case.category for case in cases) == {
        "structured": 5, "mixed_units": 5, "natural_language": 6,
        "clarification": 5, "data_quality": 5, "weak_signal": 4,
    }
    assert Counter(case.expected_status for case in cases) == {
        "ok": 17, "needs_clarification": 5, "invalid_input": 4, "unreliable_fit": 4,
    }
    assert all(case.true_rate_s_inv > 0 for case in cases if case.expected_status == "ok")


def test_baseline_respects_evidence_and_keeps_outlier():
    cases = build_dataset()
    mixed = next(case for case in cases if case.category == "mixed_units")
    result = run_baseline(mixed.experiment)
    assert result["status"] == "ok" and result["interpreted_units"] == mixed.expected_units
    supported_prose = next(case for case in cases if case.experiment.description.startswith("Readings ="))
    result = run_baseline(supported_prose.experiment)
    assert result["status"] == "ok" and result["interpreted_units"] == supported_prose.expected_units

    conflict = next(case for case in cases if case.category == "clarification" and case.experiment.time_column == "elapsed_s")
    blocked = run_baseline(conflict.experiment)
    assert blocked["status"] == "needs_clarification"
    assert blocked["validation"]["issues"][0]["code"] == "unit_conflict"
    assert blocked["estimate"] is None

    quality = next(case for case in cases if case.category == "data_quality" and case.expected_status == "ok")
    result = run_baseline(quality.experiment)
    assert result["status"] == "ok"
    assert result["metrics"]["observation_count"] == len(quality.experiment.temperature_values)
    assert any(warning["code"] == "residual_outliers" and 8 in warning["indices"] for warning in result["warnings"])


def test_weak_signal_fixtures_exercise_three_distinct_guards():
    cases = [case for case in build_dataset() if case.category == "weak_signal"]
    results = [run_baseline(case.experiment) for case in cases]
    assert all(result["status"] == "unreliable_fit" and result["estimate"] is None for result in results)
    assert {issue["code"] for result in results for issue in result["validation"]["issues"]} == {
        "near_constant_temperature", "near_zero_rate", "low_cooling_signal",
    }


def test_scoring_requires_usable_fit_and_counts_misclassified_safety_cases():
    case = next(case for case in build_dataset() if case.category == "structured")
    result = run_baseline(case.experiment)
    assert score_case(case, result)["relative_rate_error"] == pytest.approx(
        abs(result["estimate"]["cooling_rate"]["value"] / case.true_rate_s_inv - 1)
    )
    invalid_reference = replace(case, expected_status="invalid_input")
    assert score_case(invalid_reference, result)["false_acceptance"] is True
    without_rmse = {**result, "metrics": None}
    assert score_case(case, without_rmse)["fit_completed"] is False
    assert score_case(case, without_rmse)["relative_rate_error"] is None


def _structured_case():
    return next(case for case in build_dataset() if case.category == "structured")


def test_evaluation_dispatches_raw_case_and_measures_mock_api_usage():
    case = _structured_case()
    raw_keys = set(vars(case.experiment)) - {"time_values", "temperature_values"}
    seen = []

    def scripted(*, input, tools):
        raw = json.loads(next(item["content"] for item in input if item.get("role") == "user"))
        assert set(raw) == raw_keys
        assert raw["case_id"] == case.experiment.case_id
        assert "expected_units" not in json.dumps(input) and "true_rate_s_inv" not in json.dumps(input)
        steps = [
            ("normalize_experiment", dict.fromkeys([
                "time_unit", "temperature_unit", "ambient_unit", "time_evidence", "temperature_evidence", "ambient_evidence",
            ])),
            ("fit_cooling", {}),
            ("finish_analysis", {"action": "report", "fields": []}),
        ]
        step, arguments = steps[len(seen)]
        seen.append(step)
        return {
            "status": "completed", "model": "gpt-6.2-sol", "service_tier": "default",
            "output": [{"type": "function_call", "name": step, "call_id": str(len(seen)),
                        "arguments": json.dumps(arguments)}],
            "usage": {
                "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 1,
                                         "cache_write_tokens_details": {"ttl_12h_tokens": 1}},
                "output_tokens_details": {"reasoning_tokens": 3},
            },
        }

    report = run_evaluation([case], respond=scripted)
    row = report["cases"][0]
    assert row["result"] == run_baseline(case.experiment)
    assert row["api_requests"] == row["requests_with_usage"] == row["priced_requests"] == 3
    assert report["summary"]["token_usage"]["total_tokens"] == 45
    assert report["summary"]["estimated_cost_usd"] == pytest.approx(0.0002076)
    assert [step["tool"] for step in row["tool_calls"]] == seen
    assert "call_id" not in json.dumps(row)


def test_evaluation_preserves_partial_results_on_quota_error():
    def quota_error(**kwargs):
        raise ModelRequestError("api_error", "Quota unavailable.", "private-test-id", 429, "insufficient_quota")

    report = run_evaluation([_structured_case()] * 2, respond=quota_error)
    assert report["stop_reason"] == "api_access_or_connection_error"
    assert (report["evaluated_cases"], report["planned_cases"]) == (1, 2)
    assert report["summary"]["api_requests"] == 1
    assert report["summary"]["requests_with_usage"] == 0
    assert report["summary"]["estimated_cost_usd"] is None
    assert "private-test-id" not in json.dumps(report)


def test_invalid_model_response_still_counts_attempt():
    report = run_evaluation([_structured_case()], respond=lambda **kwargs: None)
    assert report["cases"][0]["actual_status"] == "incomplete_response"
    assert report["summary"]["api_requests"] == 1
    assert report["summary"]["priced_requests"] == 0


def test_offline_cli_saves_every_case_and_blocks_protocol_mismatch(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def forbidden():
        pytest.fail("The offline evaluation must not construct an API client.")

    monkeypatch.setattr("scifit.evaluate.OpenAIResponder", forbidden)
    output = tmp_path / "baseline.json"
    assert main(["--method", "baseline", "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert len(report["cases"]) == report["evaluated_cases"] == 30
    summary = report["summary"]
    assert summary["status_accuracy"]["denominator"] == 30
    assert summary["unit_interpretation_accuracy"]["denominator"] == 21
    assert summary["task_completion_rate"]["denominator"] == 17
    assert summary["false_acceptance_rate"] == {"numerator": 0, "denominator": 8, "value": 0}
    assert summary["cooling_rate_relative_error"]["eligible_cases"] == 17
    assert summary["api_requests"] == summary["token_usage"]["total_tokens"] == summary["estimated_cost_usd"] == 0
    with pytest.raises(SystemExit) as error:
        main(["--method", "agent", "--expect-protocol", "wrong", "--output", str(tmp_path / "live.json")])
    assert error.value.code == 2 and not (tmp_path / "live.json").exists()
