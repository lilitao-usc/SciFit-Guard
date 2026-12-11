"""Deterministic interpretation for the shared cooling-analysis tools."""

from scifit.experiment import (
    _TEMP_ALIASES,
    _TIME_ALIASES,
    ExperimentError,
    GuardConfig,
    _canonical_unit,
    _field_statements,
    analysis_result,
    fit_experiment,
    normalize_experiment,
    validate_experiment,
)


def run_baseline(case, *, guards=GuardConfig()):
    """Use field-bound rules to select citations and run the same analysis as the agent."""
    try:
        validate_experiment(case)
        evidence = {}
        for field, aliases in (("time", _TIME_ALIASES), ("temperature", _TEMP_ALIASES), ("ambient", _TEMP_ALIASES)):
            # Pick the first supported clause. The common validator still checks every source for conflicts.
            for quote, unit_text, _ in _field_statements(case.description, f"{field}_unit"):
                unit = _canonical_unit(unit_text, aliases)
                if unit is not None:
                    evidence[f"{field}_unit"] = unit
                    evidence[f"{field}_evidence"] = quote
                    break
        normalized = normalize_experiment(case, **evidence)
    except ExperimentError as error:
        case_id = case.case_id if isinstance(case.case_id, str) and case.case_id.strip() else None
        return analysis_result(case_id, error.status, issues=[error.issue])
    return fit_experiment(normalized, guards)
