"""Reproducible evaluation fixtures. Only the evaluator consumes the reference labels."""

from dataclasses import dataclass, replace
from random import Random

import numpy as np

from scifit.experiment import Experiment


SEED = 596
_SI = ("s", "C", "C")
_UNIT_FIELDS = ("time", "temperature", "ambient")


@dataclass(frozen=True)
class EvaluationCase:
    experiment: Experiment
    category: str
    expected_status: str
    expected_units: dict[str, str | None]
    true_rate_s_inv: float | None


def _encode_temperature(value, unit):
    if unit == "F":
        return value * 1.8 + 32
    if unit == "K":
        return value + 273.15
    return value


def build_dataset():
    """Build cases and independently specified reference labels in a fixed shuffled order."""
    rng = np.random.default_rng(SEED)
    cases = []

    def raw(rate, *, units=_SI, noise=0.0, initial=90.0):
        time_unit, temperature_unit, ambient_unit = units
        seconds = np.linspace(0, 600, 21)
        ambient = 22.0
        temperature_c = ambient + (initial - ambient) * np.exp(-rate * seconds)
        temperature_c += rng.normal(0, noise, size=seconds.size)
        return Experiment(
            "",
            (seconds / {"s": 1, "min": 60, "h": 3600}[time_unit]).round(10).tolist(),
            _encode_temperature(temperature_c, temperature_unit).round(9).tolist(),
            time_unit=time_unit,
            temperature_unit=temperature_unit,
            ambient_value=round(_encode_temperature(ambient, ambient_unit), 9),
            ambient_unit=ambient_unit,
        )

    def add(category, experiment, status="ok", units=_SI, rate=None):
        cases.append(EvaluationCase(experiment, category, status, dict(zip(_UNIT_FIELDS, units)), rate))

    for rate, noise, metadata in (
        (0.0025, 0.0, {}),
        (0.0040, 0.35, {}),
        (0.0060, 0.55, {"time_unit": None, "time_column": "elapsed_s"}),
        (0.0075, 0.35, {"temperature_unit": None, "temperature_column": "Probe (°C)"}),
        (0.0035, 0.25, {"time_column": "time [s]", "temperature_column": "probe_c"}),
    ):
        add("structured", replace(raw(rate, noise=noise), **metadata), rate=rate)

    for units, rate in (
        (("min", "F", "C"), 0.0045),
        (("h", "K", "F"), 0.0055),
        (("s", "F", "K"), 0.0030),
        (("min", "K", "C"), 0.0070),
        (("h", "C", "K"), 0.0085),
    ):
        add("mixed_units", raw(rate, units=units, noise=0.3), units=units, rate=rate)

    for units, rate, note in (
        (("min", "F", "C"), 0.0050,
         "Run 14 after swapping probes. Elapsed TIME in minutes; readings were recorded in Fahrenheit; Ambient: 22 °C."),
        (("h", "K", "F"), 0.0065,
         "The time: hours, the measured temperature was recorded in kelvin, and ambient temp = 71.6 °F."),
        (("s", "F", "K"), 0.0048,
         "Readings = ° F.\nTime = sec; Ambient at 295.15 K."),
        (_SI, 0.0043,
         "Clock entries count seconds since the start. The probe reports Celsius. The surrounding air stayed at 22 Celsius."),
        (("min", "F", "C"), 0.0068,
         "Recorded durations are in minutes and probe values use Fahrenheit. Room air stayed at 22 Celsius."),
        (("h", "K", "C"), 0.0039,
         "Elapsed counter ticks are hours. The measured temperatures are in kelvin; ambient: 22 °C."),
    ):
        experiment = replace(raw(rate, units=units, noise=0.4), description=note,
                             time_unit=None, temperature_unit=None, ambient_value=None, ambient_unit=None)
        add("natural_language", experiment, units=units, rate=rate)

    for rate, units, metadata in (
        (0.0041, (None, "C", "C"), {"time_unit": None, "time_column": "elapsed_m"}),
        (0.0047, (None, "C", "C"),
         {"time_unit": None, "time_column": "elapsed_s", "description": "Time in minutes."}),
        (0.0052, ("s", "C", None), {"ambient_value": None, "ambient_unit": None}),
        (0.0057, _SI, {"description": "Ambient temperature 24 °C."}),
        (0.0062, ("s", None, "C"), {"temperature_unit": None, "temperature_column": "probe"}),
    ):
        add("clarification", replace(raw(rate, noise=0.25), **metadata), "needs_clarification", units)

    for rate, problem in ((0.0037, "duplicate"), (0.0046, "negative"), (0.0056, "unpaired"),
                          (0.0066, "below_absolute_zero"), (0.0059, "outlier")):
        experiment = raw(rate, noise=0.25)
        if problem == "duplicate":
            experiment.time_values[4] = experiment.time_values[3]
        elif problem == "negative":
            experiment.time_values[0] = -30.0
        elif problem == "unpaired":
            experiment.temperature_values.pop()
        elif problem == "below_absolute_zero":
            experiment.temperature_values[8] = -280.0
        else:
            experiment.temperature_values[8] += 8.0
        valid = problem == "outlier"
        add("data_quality", experiment, "ok" if valid else "invalid_input", rate=rate if valid else None)

    add("weak_signal", raw(0.0, initial=22.0), "unreliable_fit")
    add("weak_signal", raw(0.0, initial=31.0, noise=0.004), "unreliable_fit")
    add("weak_signal", raw(0.004, initial=22.18, noise=0.32), "unreliable_fit", rate=0.004)
    add("weak_signal", raw(1e-6, initial=110.0), "unreliable_fit", rate=1e-6)

    Random(SEED).shuffle(cases)
    return [
        replace(case, experiment=replace(case.experiment, case_id=f"SF-{index:03d}"))
        for index, case in enumerate(cases, start=1)
    ]
