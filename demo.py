"""Generate and fit a reproducible synthetic cooling experiment."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from scifit.cooling import cooling_model, fit_cooling_curve


def main():
    initial_temperature = 90.0
    ambient_temperature = 22.0
    true_rate = 0.005
    time = np.arange(0, 601, 30)
    true_temperature = cooling_model(
        time, initial_temperature, ambient_temperature, true_rate
    )
    rng = np.random.default_rng(42)
    measured_temperature = true_temperature + rng.normal(0, 0.5, size=time.size)

    fit = fit_cooling_curve(time, measured_temperature, ambient_temperature)
    residuals = measured_temperature - fit.predicted_temperatures
    relative_error = abs(fit.cooling_rate - true_rate) / true_rate

    root = Path(__file__).resolve().parent
    csv_path = root / "data" / "cooling_experiment.csv"
    plot_path = root / "results" / "cooling_fit.png"
    csv_path.parent.mkdir(exist_ok=True)
    plot_path.parent.mkdir(exist_ok=True)
    np.savetxt(
        csv_path,
        np.column_stack((time, measured_temperature, true_temperature)),
        delimiter=",",
        header="time_s,measured_temp_c,true_temp_c",
        comments="",
        fmt=("%d", "%.17g", "%.17g"),
    )

    plot_time = np.linspace(time[0], time[-1], 300)
    fig = Figure(figsize=(8, 5.5), layout="constrained")
    fit_ax, residual_ax = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1.3))
    fit_ax.plot(
        plot_time,
        cooling_model(
            plot_time, fit.initial_temperature, ambient_temperature, fit.cooling_rate
        ),
        color="#215c98",
        linewidth=2.5,
        label="Fitted curve",
    )
    fit_ax.plot(
        plot_time,
        cooling_model(plot_time, initial_temperature, ambient_temperature, true_rate),
        color="#bf580b",
        linestyle="--",
        label="True curve",
    )
    fit_ax.scatter(
        time,
        measured_temperature,
        facecolors="white",
        edgecolors="#243746",
        zorder=3,
        label="Noisy measurements",
    )
    fit_ax.axhline(
        ambient_temperature, color="0.45", linestyle=":",
        label=f"Ambient ({ambient_temperature:g} °C)",
    )
    fit_ax.set(title="Synthetic Newton cooling experiment", ylabel="Temperature (°C)")
    fit_ax.legend(loc="upper right")

    residual_ax.axhline(0, color="0.45", linestyle=":")
    residual_ax.scatter(time, residuals, color="#215c98")
    residual_ax.set(xlabel="Time (s)", ylabel="Residual (°C)")
    for ax in (fit_ax, residual_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.9")
    fig.savefig(plot_path, dpi=180)

    print(f"True cooling rate:      {true_rate:.9f} s^-1")
    print(f"Estimated cooling rate: {fit.cooling_rate:.9f} s^-1")
    print(f"Relative error:         {relative_error:.4%}")
    print(f"RMSE:                   {fit.rmse:.4f} deg C")
    print(f"Saved {csv_path.relative_to(root)} and {plot_path.relative_to(root)}")


if __name__ == "__main__":
    main()
