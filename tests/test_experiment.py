from dataclasses import replace

import numpy as np
import pytest

from scifit.cooling import cooling_model
from scifit.experiment import Experiment, ExperimentError, GuardConfig, fit_experiment, normalize_experiment


def cooling_case(rate=0.005):
    time = np.arange(0, 601, 30)
    measured = cooling_model(time, 200, 22, rate)
    return Experiment("cooling", time.tolist(), measured.tolist(),
                      time_unit="s", temperature_unit="C", ambient_value=22, ambient_unit="C")


@pytest.mark.parametrize(
    ("updates", "code"),
    [
        ({"time_values": [0, 30, 30]}, "invalid_pair_count"),
        ({"time_values": [0, 30, 30], "temperature_values": [90, 80, 70]}, "invalid_time"),
        ({"time_values": [0, 30, 20], "temperature_values": [90, 80, 70]}, "invalid_time"),
        ({"time_values": [-1, 30, 60], "temperature_values": [90, 80, 70]}, "invalid_time"),
        ({"temperature_values": [90, float("nan"), 70]}, "nonfinite_data"),
        ({"temperature_values": [90, True, 70]}, "nonfinite_data"),
        ({"temperature_values": [90, 80, -274], "time_values": [0, 30, 60]}, "below_absolute_zero"),
        ({"ambient_value": -1, "ambient_unit": "K"}, "below_absolute_zero"),
        ({"time_values": [0, 1e307, 1e308], "temperature_values": [90, 80, 70], "time_unit": "h"},
         "conversion_overflow"),
    ],
)
def test_bad_observations(updates, code):
    with pytest.raises(ExperimentError) as error:
        normalize_experiment(replace(cooling_case(), **updates))
    assert error.value.status == "invalid_input"
    assert error.value.issue["code"] == code


@pytest.mark.parametrize(
    ("updates", "code"),
    [
        ({"ambient_value": None, "ambient_unit": None}, "missing_ambient"),
        ({"ambient_value": None}, "missing_ambient"),
        ({"ambient_unit": None}, "missing_unit"),
        ({"description": "Elapsed time in minutes."}, "unit_conflict"),
        ({"time_column": "time_ms"}, "ambiguous_unit"),
        ({"description": "Readings in degrees."}, "ambiguous_unit"),
        ({"description": "Time in seconds or minutes."}, "ambiguous_unit"),
        ({"description": "Time in seconds, or minutes."}, "ambiguous_unit"),
        ({"description": "Ambient: 22.5 °C."}, "ambient_conflict"),
    ],
)
def test_missing_or_conflicting_metadata(updates, code):
    with pytest.raises(ExperimentError) as error:
        normalize_experiment(replace(cooling_case(), **updates))
    assert error.value.status == "needs_clarification"
    assert error.value.issue["code"] == code


def test_evidence_is_field_bound_and_ambient_can_be_parsed():
    case = replace(cooling_case(), time_unit=None, ambient_value=None, ambient_unit=None,
                   description="Elapsed time in seconds; Ambient:22.25 °C.")
    with pytest.raises(ExperimentError, match="exact source"):
        normalize_experiment(case)
    with pytest.raises(ExperimentError, match="field-bound"):
        normalize_experiment(case, time_evidence="Ambient:22.25 °C")
    with pytest.raises(ExperimentError, match="established by"):
        normalize_experiment(case, time_unit="min", time_evidence="Elapsed time in seconds")
    validated = normalize_experiment(case, time_unit="s", time_evidence="Elapsed time in seconds",
                                     ambient_unit="C", ambient_evidence="Ambient:22.25 °C")
    assert validated.ambient_c == 22.25


def test_logger_note_conflicts_with_time_header():
    case = replace(cooling_case(), time_unit=None, time_column="elapsed_s",
                   description="Data logger settings: Time in minutes.")
    with pytest.raises(ExperimentError) as caught:
        normalize_experiment(case)
    assert caught.value.status == "needs_clarification"
    assert caught.value.issue["code"] == "unit_conflict"
    assert caught.value.issue["fields"] == ["time_unit"]


def test_prefixed_unit_declaration_requires_its_exact_field_clause():
    case = replace(cooling_case(), time_unit=None, description="Note: Time in minutes.")
    for quote, code in ((None, "evidence_required"), ("minutes", "invalid_evidence")):
        with pytest.raises(ExperimentError) as caught:
            normalize_experiment(case, time_unit="min", time_evidence=quote)
        assert caught.value.issue["code"] == code
    normalized = normalize_experiment(case, time_unit="min", time_evidence="Time in minutes")
    assert normalized.interpreted_units["time"] == "min"
    np.testing.assert_allclose(normalized.time_s, np.asarray(case.time_values) * 60)


@pytest.mark.parametrize("note", [
    "Data logger settings: Calibration time in minutes.",
    "Note: Allow several minutes for calibration.",
    "Example: Time in minutes.",
])
def test_unrelated_note_cannot_supply_or_override_a_time_unit(note):
    case = replace(cooling_case(), time_unit=None, description=note)
    with pytest.raises(ExperimentError) as caught:
        normalize_experiment(case)
    assert caught.value.issue["code"] == "missing_unit"
    assert normalize_experiment(replace(case, time_column="elapsed_s")).interpreted_units["time"] == "s"


@pytest.mark.parametrize("center", [22.0, 80.0])
def test_constant_temperature_at_or_above_ambient(center):
    case = replace(cooling_case(), temperature_values=[center] * 21)
    result = fit_experiment(normalize_experiment(case))
    assert result["status"] == "unreliable_fit"
    assert result["estimate"] is None
    assert result["validation"]["issues"][0]["code"] == "near_constant_temperature"


def test_near_constant_temperature():
    temperatures = np.linspace(80.02, 79.99, 21).tolist()
    result = fit_experiment(normalize_experiment(replace(cooling_case(), temperature_values=temperatures)))
    assert result["status"] == "unreliable_fit"
    assert result["validation"]["issues"][0]["code"] == "near_constant_temperature"


@pytest.mark.parametrize("later", [[22, 22, 22, 22], [22.05, 21.95, 22.01, 21.99]])
def test_cooling_completed_between_samples(later):
    case = replace(cooling_case(), time_values=[0, 60, 120, 180, 240], temperature_values=[90, *later])
    result = fit_experiment(normalize_experiment(case))
    assert result["status"] == "unreliable_fit"
    assert result["estimate"] is None
    assert result["validation"]["issues"][0]["code"] == "unresolved_cooling"


@pytest.mark.parametrize("rate", [0.25, 0.00005])
def test_resolved_fast_and_slow_cooling_still_recover_rate(rate):
    result = fit_experiment(normalize_experiment(cooling_case(rate)))
    assert result["status"] == "ok"
    assert result["estimate"]["cooling_rate"]["value"] == pytest.approx(rate)


def test_unresolved_cooling_uses_the_configured_temperature_tolerance():
    # At 30 seconds the excess is 0.098 °C, between the default and configured tolerances.
    case = normalize_experiment(cooling_case(rate=0.25))
    result = fit_experiment(case, GuardConfig(min_temperature_span_c=0.1))
    assert result["validation"]["issues"][0]["code"] == "unresolved_cooling"


def test_near_zero_rate_over_window():
    result = fit_experiment(normalize_experiment(cooling_case(rate=1e-6)))
    assert result["status"] == "unreliable_fit"
    assert "near_zero_rate" in {issue["code"] for issue in result["validation"]["issues"]}
    assert result["validation"]["diagnostics"]["observed_span_c"] > 0.05


def test_low_signal_threshold_is_configurable():
    case = replace(cooling_case(), time_values=[0, 30, 60, 90, 120, 150],
                   temperature_values=[25.4, 23.3, 25.7, 22.9, 24.6, 23.8])
    normalized = normalize_experiment(case)
    blocked = fit_experiment(normalized)
    assert blocked["status"] == "unreliable_fit"
    assert "low_cooling_signal" in {issue["code"] for issue in blocked["validation"]["issues"]}
    assert blocked["metrics"]["rmse"]["value"] > 0
    allowed = fit_experiment(normalized, GuardConfig(signal_to_rmse=0.1))
    assert allowed["status"] == "ok"
    assert allowed["validation"]["diagnostics"]["thresholds"]["signal_to_rmse"] == 0.1


def test_outlier_warning_retains_each_observation():
    case = cooling_case()
    case.temperature_values[12] += 8.0
    result = fit_experiment(normalize_experiment(case))
    assert result["status"] == "ok"
    assert len(result["series"]["predicted_c"]) == len(case.time_values)
    assert result["series"]["measured_c"] == case.temperature_values
    assert result["warnings"][0]["code"] == "residual_outliers"
    assert 12 in result["warnings"][0]["indices"]
