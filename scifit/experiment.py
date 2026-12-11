"""Shared experiment input, unit validation, and cooling analysis."""

import re
import warnings
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import OptimizeWarning

from scifit.cooling import fit_cooling_curve
from scifit.units import temperature_to_celsius, time_to_seconds


@dataclass(frozen=True)
class Experiment:
    case_id: str
    time_values: list[float]
    temperature_values: list[float]
    description: str = ""
    time_column: str | None = None
    temperature_column: str | None = None
    time_unit: str | None = None
    temperature_unit: str | None = None
    ambient_value: float | None = None
    ambient_unit: str | None = None


@dataclass(frozen=True)
class GuardConfig:
    signal_to_rmse: float = 3.0
    min_temperature_span_c: float = 0.05
    min_rate_times_span: float = 0.001
    residual_mad_multiplier: float = 3.5

    def __post_init__(self):
        for value in vars(self).values():
            if not _finite_number(value) or value <= 0:
                raise ValueError("Guard thresholds must be finite and positive.")


@dataclass(frozen=True)
class NormalizedExperiment:
    case_id: str
    time_s: np.ndarray
    temperature_c: np.ndarray
    ambient_c: float
    interpreted_units: dict[str, str]


class ExperimentError(ValueError):
    def __init__(self, status, code, message, fields=()):
        super().__init__(message)
        self.status = status
        self.issue = {"code": code, "message": message, "fields": list(fields)}


_TIME_ALIASES = {
    "s": ("seconds", "second", "sec", "s"),
    "min": ("minutes", "minute", "min"),
    "h": ("hours", "hour", "hr", "h"),
}
_TEMP_ALIASES = {
    "C": ("celsius", "°c", "c"),
    "F": ("fahrenheit", "°f", "f"),
    "K": ("kelvin", "k"),
}
_FIELD_PATTERNS = {
    "time_unit": r"(?:the\s+)?(?:elapsed\s+)?times?",
    "temperature_unit": r"(?:the\s+)?(?:(?:measured|sample)\s+)?(?:temperatures?|readings)",
    "ambient_unit": r"(?:the\s+)?ambient(?:\s+(?:temperature|temp))?",
}
_UNIT_JOIN = r"(?:\s+(?:(?:is|are|was|were)\s+)?(?:(?:measured|recorded|reported)\s+)?in\s+|\s*[:=]\s*)"
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NEXT_FIELD = "|".join(_FIELD_PATTERNS.values())
_CLAUSE_SEPARATOR = re.compile(
    rf"[;\n]|\.(?=\s|$)|(?:,\s*(?:and\s+)?|\s+and\s+)(?=(?:{_NEXT_FIELD})\b)",
    re.IGNORECASE,
)
_NOTE_PREFIX = re.compile(r"^(?:notes?|comments?|(?:data\s+)?logger\s+settings)\s*:\s*", re.IGNORECASE)
_HEADER_SUFFIX = re.compile(r"(?:_([^_\s]+)|\(([^()]+)\)|\[([^\[\]]+)\])\s*$")
_OTHER_UNIT_SUFFIXES = {"ms", "msec", "milliseconds", "m", "d", "days", "r", "rankine", "°r"}


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def validate_experiment(case):
    """Check raw input without altering observation order or values."""
    if not isinstance(case.case_id, str) or not case.case_id.strip():
        raise ExperimentError("invalid_input", "invalid_case_id", "Provide a case ID.")
    for name in ("description", "time_column", "temperature_column", "time_unit", "temperature_unit", "ambient_unit"):
        value = getattr(case, name)
        if value is not None and not isinstance(value, str):
            raise ExperimentError("invalid_input", "invalid_text", f"{name} must be text.", (name,))
    for name in ("time_values", "temperature_values"):
        values = getattr(case, name)
        if not isinstance(values, (list, tuple)) or not all(map(_finite_number, values)):
            raise ExperimentError("invalid_input", "nonfinite_data", f"{name} must contain finite numbers.", (name,))
    if len(case.time_values) != len(case.temperature_values) or len(case.time_values) < 3:
        raise ExperimentError("invalid_input", "invalid_pair_count", "Provide at least three paired observations.")
    if case.time_values[0] < 0 or any(
        later <= earlier for earlier, later in zip(case.time_values, case.time_values[1:])
    ):
        raise ExperimentError("invalid_input", "invalid_time", "Time must be non-negative and strictly increasing.")
    if case.ambient_value is not None and not _finite_number(case.ambient_value):
        raise ExperimentError("invalid_input", "invalid_ambient", "Ambient temperature must be a finite number.",
                              ("ambient_value",))


def _canonical_unit(text, aliases):
    text = re.sub(r"°\s+", "°", text.strip().lower())
    return next((unit for unit, names in aliases.items() if text in names), None)


def _field_statements(description, field):
    """Read explicit, field-bound clauses while retaining their source text."""
    label = _FIELD_PATTERNS[field]
    if field == "ambient_unit":
        declaration = rf"{label}(?:\s+(?:is|was|at))?(?:\s*[:=]\s*|\s+)({_NUMBER})\s*([^\d\s].*)"
        marker = rf"{label}(?:\s|[:=]|$)"
    else:
        declaration = rf"{label}{_UNIT_JOIN}(.+)"
        marker = rf"{label}{_UNIT_JOIN}"
    for raw in _CLAUSE_SEPARATOR.split(description or ""):
        clause = _NOTE_PREFIX.sub("", raw.strip())
        match = re.fullmatch(declaration, clause, re.IGNORECASE)
        if match and field == "ambient_unit":
            yield clause, match[2], float(match[1])
        elif match:
            yield clause, match[1], None
        elif re.match(marker, clause, re.IGNORECASE):
            yield clause, "", None


def _resolve_unit(case, field, column, citation, selected, aliases):
    explicit = getattr(case, field)
    sources = [(None, explicit, None)] if explicit is not None else []
    header = _HEADER_SUFFIX.search(column or "")
    if header:
        suffix = next(group for group in header.groups() if group is not None)
        if _canonical_unit(suffix, aliases) or header[1] is None or suffix.lower() in _OTHER_UNIT_SUFFIXES:
            sources.append((None, suffix, None))
    sources.extend(_field_statements(case.description, field))

    candidates = [(_canonical_unit(unit, aliases), quote, value) for quote, unit, value in sources]
    units = {unit for unit, _, _ in candidates if unit is not None}
    human_field = field.replace("_", " ")
    if len(units) > 1:
        raise ExperimentError("needs_clarification", "unit_conflict",
                              f"Confirm the {human_field}. Sources specify conflicting units.", (field,))
    if any(unit is None for unit, _, _ in candidates):
        raise ExperimentError("needs_clarification", "ambiguous_unit",
                              f"Specify a single supported {human_field}.", (field,))
    if not units:
        if field == "ambient_unit" and case.ambient_value is None:
            raise ExperimentError("needs_clarification", "missing_ambient",
                                  "Provide the ambient temperature and its unit.", ("ambient_value", "ambient_unit"))
        raise ExperimentError("needs_clarification", "missing_unit", f"Specify the {human_field}.", (field,))
    if citation is not None and all(quote != citation for _, quote, _ in candidates):
        raise ExperimentError("invalid_tool_call", "invalid_evidence",
                              f"Cite an explicit, field-bound clause for the {human_field}.", (field,))
    if citation is None and all(quote is not None for _, quote, _ in candidates):
        raise ExperimentError("invalid_tool_call", "evidence_required",
                              f"Cite the exact source clause for the {human_field}.", (field,))
    unit = units.pop()
    if (citation is not None or selected is not None) and selected != unit:
        raise ExperimentError("invalid_tool_call", "unit_evidence_mismatch",
                              f"Select the {human_field} established by the cited sources.", (field,))
    return unit, [value for _, _, value in candidates if value is not None]


def normalize_experiment(
    case, *, time_unit=None, temperature_unit=None, ambient_unit=None,
    time_evidence=None, temperature_evidence=None, ambient_evidence=None,
):
    """Resolve units with source evidence and convert to seconds and Celsius."""
    validate_experiment(case)
    time_unit, _ = _resolve_unit(case, "time_unit", case.time_column, time_evidence, time_unit, _TIME_ALIASES)
    temperature_unit, _ = _resolve_unit(
        case, "temperature_unit", case.temperature_column, temperature_evidence, temperature_unit, _TEMP_ALIASES
    )
    # A bare ambient value and its unit must come from the same declaration.
    ambient_unit, prose_ambient_values = _resolve_unit(
        case, "ambient_unit", None, ambient_evidence, ambient_unit, _TEMP_ALIASES
    )
    ambient_values = set(prose_ambient_values)
    if case.ambient_value is not None:
        if case.ambient_unit is None:
            raise ExperimentError("needs_clarification", "missing_ambient_unit",
                                  "Specify the unit of the structured ambient value.", ("ambient_unit",))
        ambient_values.add(case.ambient_value)
    if not ambient_values:
        raise ExperimentError("needs_clarification", "missing_ambient",
                              "Provide the ambient temperature value.", ("ambient_value",))
    if len(ambient_values) != 1:
        raise ExperimentError("needs_clarification", "ambient_conflict",
                              "Confirm the ambient temperature value. Sources disagree.", ("ambient_value",))
    ambient_value = ambient_values.pop()
    with np.errstate(over="ignore", invalid="ignore"):
        time_s = time_to_seconds(case.time_values, time_unit)
        temperature_c = temperature_to_celsius(case.temperature_values, temperature_unit)
        ambient_c = float(temperature_to_celsius(ambient_value, ambient_unit))
    if not (np.isfinite(time_s).all() and np.isfinite(temperature_c).all() and isfinite(ambient_c)):
        raise ExperimentError("invalid_input", "conversion_overflow", "Converted values must be finite.")
    if np.any(np.diff(time_s) <= 0):
        raise ExperimentError("invalid_input", "invalid_time", "Converted times must be strictly increasing.")
    if np.any(temperature_c < -273.15) or ambient_c < -273.15:
        raise ExperimentError("invalid_input", "below_absolute_zero", "Temperatures cannot be below absolute zero.")
    return NormalizedExperiment(case.case_id, time_s, temperature_c, ambient_c,
                                {"time": time_unit, "temperature": temperature_unit, "ambient": ambient_unit})


def analysis_result(case_id, status, *, interpreted_units=None, estimate=None, metrics=None,
                    issues=(), diagnostics=None, warnings=(), series=None):
    """Build the result contract shared by any experiment interpreter."""
    return {
        "case_id": case_id,
        "status": status,
        "interpreted_units": interpreted_units,
        "estimate": estimate,
        "metrics": metrics,
        "validation": {
            "status": "passed" if status == "ok" else "blocked",
            "issues": list(issues),
            "diagnostics": diagnostics,
        },
        "warnings": list(warnings),
        "questions": [issue["message"] for issue in issues] if status == "needs_clarification" else [],
        "series": series,
    }


def _check(code, message):
    return {"code": code, "message": message, "fields": []}


def fit_experiment(experiment, guards=GuardConfig()):
    """Fit a validated experiment and apply configurable heuristic checks."""
    time = experiment.time_s
    temperature = experiment.temperature_c
    ambient = experiment.ambient_c
    span = float(time[-1] - time[0])
    metrics = {"observation_count": len(time), "rmse": None}
    diagnostics = {"thresholds": vars(guards).copy(), "observation_span_s": span}
    shared = {"interpreted_units": experiment.interpreted_units, "metrics": metrics,
              "diagnostics": diagnostics}

    with np.errstate(over="ignore", invalid="ignore"):
        observed_span = float(np.ptp(temperature))
    if not isfinite(observed_span):
        issue = _check("temperature_range_overflow", "The observed temperature range exceeds numeric precision.")
        return analysis_result(experiment.case_id, "invalid_input", issues=[issue], **shared)
    diagnostics["observed_span_c"] = observed_span
    if observed_span <= guards.min_temperature_span_c:
        issue = _check("near_constant_temperature", "Observed temperature variation is below the configured threshold.")
        return analysis_result(experiment.case_id, "unreliable_fit", issues=[issue], **shared)

    tolerance = guards.min_temperature_span_c
    within_ambient = (temperature >= ambient - tolerance) & (temperature <= ambient + tolerance)
    if not within_ambient[0] and within_ambient[1:].all():
        issue = _check("unresolved_cooling", "Only the first reading differs from ambient beyond tolerance. "
                       "The samples do not resolve the cooling rate.")
        return analysis_result(experiment.case_id, "unreliable_fit", issues=[issue], **shared)

    try:
        with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise"):
            warnings.simplefilter("error", OptimizeWarning)
            fit = fit_cooling_curve(time, temperature, ambient)
            residuals = temperature - fit.predicted_temperatures
            fitted_drop = float(fit.predicted_temperatures[0] - fit.predicted_temperatures[-1])
            deviations = np.abs(residuals - np.median(residuals))
            mad = float(np.median(deviations))
        rate_times_span = fit.cooling_rate * span
        noise_threshold = guards.signal_to_rmse * fit.rmse
        residual_threshold = max(guards.min_temperature_span_c, guards.residual_mad_multiplier * 1.4826 * mad)
        if not all(map(isfinite, (fit.cooling_rate, fit.initial_temperature, fit.rmse, fitted_drop,
                                  rate_times_span, noise_threshold, residual_threshold))):
            raise FloatingPointError
    except (ValueError, RuntimeError, OverflowError, FloatingPointError, OptimizeWarning):
        issue = _check("fit_failed", "The solver could not produce reliable finite diagnostics.")
        return analysis_result(experiment.case_id, "unreliable_fit", issues=[issue], **shared)

    metrics["rmse"] = {"value": fit.rmse, "unit": "°C"}
    diagnostics.update(fitted_drop_c=fitted_drop, rate_times_span=rate_times_span,
                       low_signal_threshold_c=noise_threshold)
    issues = []
    if fit.initial_temperature <= ambient:
        issues.append(_check("not_cooling", "The fitted initial temperature is at or below ambient."))
    if rate_times_span <= guards.min_rate_times_span:
        issues.append(_check("near_zero_rate", "Estimated cooling over the observation window is close to zero."))
    if fitted_drop <= noise_threshold:
        issues.append(_check("low_cooling_signal", "Fitted temperature drop is below the heuristic signal threshold."))

    flags = []
    anomalous_indices = np.flatnonzero(deviations > residual_threshold).tolist()
    if anomalous_indices:
        flags.append({**_check("residual_outliers", "Large residuals were flagged. All observations were retained."),
                      "indices": anomalous_indices})
    estimate = None if issues else {
        "cooling_rate": {"value": fit.cooling_rate, "unit": "s^-1"},
        "initial_temperature": {"value": fit.initial_temperature, "unit": "°C"},
        "ambient_temperature": {"value": ambient, "unit": "°C"},
    }
    series = {
        "time_s": time.tolist(),
        "measured_c": temperature.tolist(),
        "predicted_c": fit.predicted_temperatures.tolist(),
        "residual_c": residuals.tolist(),
    }
    return analysis_result(experiment.case_id, "unreliable_fit" if issues else "ok",
                           estimate=estimate, issues=issues, warnings=flags, series=series, **shared)
