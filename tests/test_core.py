import numpy as np
import pytest

from scifit.cooling import cooling_model, fit_cooling_curve
from scifit.units import time_to_seconds, temperature_to_celsius


def test_exact_parameter_recovery():
    time = np.arange(0, 601, 60)
    temperature = cooling_model(time, 90, 22, 0.005)

    result = fit_cooling_curve(time, temperature, 22)

    assert result.cooling_rate == pytest.approx(0.005)
    assert result.initial_temperature == pytest.approx(90)
    assert result.rmse < 1e-8


def test_minutes_to_seconds():
    result = time_to_seconds([0, 1, 2], "min")
    np.testing.assert_allclose(result, [0, 60, 120])


def test_hours_to_seconds():
    result = time_to_seconds([0, 1, 2], "hours")
    np.testing.assert_allclose(result, [0, 3600, 7200])


def test_fahrenheit_to_celsius():
    result = temperature_to_celsius([32, 212], "F")
    np.testing.assert_allclose(result, [0, 100])


def test_kelvin_to_celsius():
    result = temperature_to_celsius([273.15, 373.15], "K")
    np.testing.assert_allclose(result, [0, 100])


def test_unsupported_time_unit():
    with pytest.raises(ValueError):
        time_to_seconds([1, 2], "unknown")


def test_unsupported_temperature_unit():
    with pytest.raises(ValueError):
        temperature_to_celsius([20, 30], "unknown")


def test_invalid_time_sequence():
    with pytest.raises(ValueError):
        fit_cooling_curve([0, 60, 30], [90, 80, 70], 22)


def test_fitting_with_converted_units():
    time_seconds = np.arange(0, 601, 60)
    temperature_c = cooling_model(time_seconds, 90, 22, 0.005)

    time_minutes = time_seconds / 60
    temperature_f = temperature_c * 9 / 5 + 32

    result = fit_cooling_curve(
        time_to_seconds(time_minutes, "min"),
        temperature_to_celsius(temperature_f, "F"),
        float(temperature_to_celsius(71.6, "F")),
    )

    assert result.cooling_rate == pytest.approx(0.005)
    assert result.rmse < 1e-8