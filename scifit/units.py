"""Unit conversion for cooling experiment data."""

import numpy as np


def time_to_seconds(values, unit):
    """Convert time measurements to seconds."""
    values = np.asarray(values, dtype=float)
    unit = unit.strip().lower()

    factors = {
        "s": 1.0,
        "sec": 1.0,
        "second": 1.0,
        "seconds": 1.0,
        "min": 60.0,
        "minute": 60.0,
        "minutes": 60.0,
        "h": 3600.0,
        "hr": 3600.0,
        "hour": 3600.0,
        "hours": 3600.0,
    }

    if unit not in factors:
        raise ValueError(f"Unsupported time unit: {unit}")

    return values * factors[unit]


def temperature_to_celsius(values, unit):
    """Convert temperature measurements to Celsius."""
    values = np.asarray(values, dtype=float)
    unit = unit.strip().lower()

    if unit in ("c", "°c", "celsius"):
        return values

    if unit in ("f", "°f", "fahrenheit"):
        return (values - 32.0) * 5.0 / 9.0

    if unit in ("k", "kelvin"):
        return values - 273.15

    raise ValueError(f"Unsupported temperature unit: {unit}")