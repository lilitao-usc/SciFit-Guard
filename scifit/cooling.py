"""Numerical model and parameter fitting for cooling experiments."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class FitResult:
    cooling_rate: float
    initial_temperature: float
    ambient_temperature: float
    rmse: float
    predicted_temperatures: np.ndarray


def cooling_model(time, initial_temp, ambient_temp, cooling_rate):
    """Calculate temperature using Newton's law of cooling."""
    time = np.asarray(time, dtype=float)

    return ambient_temp + (
        initial_temp - ambient_temp
    ) * np.exp(-cooling_rate * time)


def fit_cooling_curve(time, temperature, ambient_temp):
    """Estimate cooling parameters from experimental observations."""
    time = np.asarray(time, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    ambient_temp = float(ambient_temp)

    if time.ndim != 1 or temperature.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(time) != len(temperature) or len(time) < 3:
        raise ValueError("At least three paired observations are required.")

    if not (
        np.all(np.isfinite(time))
        and np.all(np.isfinite(temperature))
        and np.isfinite(ambient_temp)
    ):
        raise ValueError("Inputs must contain finite values.")

    if np.any(time < 0) or np.any(np.diff(time) <= 0):
        raise ValueError("Time must be non-negative and strictly increasing.")

    def model(t, initial_temp, cooling_rate):
        return cooling_model(
            t, initial_temp, ambient_temp, cooling_rate
        )

    initial_guess = [
        temperature[0],
        1.0 / (time[-1] - time[0])
    ]

    params, _ = curve_fit(
        model,
        time,
        temperature,
        p0=initial_guess,
        bounds=([-np.inf, 0], [np.inf, np.inf]),
        maxfev=10000
    )

    initial_temp, cooling_rate = params
    predicted = model(time, initial_temp, cooling_rate)

    rmse = np.sqrt(np.mean((temperature - predicted) ** 2))

    return FitResult(
        cooling_rate=float(cooling_rate),
        initial_temperature=float(initial_temp),
        ambient_temperature=ambient_temp,
        rmse=float(rmse),
        predicted_temperatures=predicted
    )