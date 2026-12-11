"""Render the final comparison figure from the four saved evaluation reports."""

import json
from pathlib import Path
from statistics import fmean

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


RESULTS = Path(__file__).resolve().parent / "results"
SHARED = "#236D77"
BASELINE = "#697586"
ACCENT = "#AD5426"
INK = "#182C38"
GRID = "#DFE7EB"
SCORES = {
    "status_accuracy": "Status accuracy",
    "unit_interpretation_accuracy": "Unit interpretation",
    "task_completion_rate": "Task completion",
}
CATEGORIES = {
    "structured": "Structured",
    "mixed_units": "Mixed units",
    "natural_language": "Natural-language notes",
    "clarification": "Clarification required",
    "data_quality": "Data quality",
    "weak_signal": "Weak signal",
}


def _axis(axis, title):
    axis.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, labelcolor=INK, labelsize=10, pad=6)
    axis.invert_yaxis()


def _scores(axis, title, labels, counts, show_percentage):
    rates = [correct / total for correct, total in counts]
    colors = [ACCENT if rate <= 0.5 else SHARED for rate in rates]
    axis.barh(labels, rates, height=0.55, color=colors)
    for index, ((correct, total), rate) in enumerate(zip(counts, rates)):
        label = f"{rate:.1%} ({correct}/{total})" if show_percentage else f"{correct}/{total}"
        axis.annotate(label, (rate, index), xytext=(-7, 0), textcoords="offset points",
                      ha="right", va="center", color="white", fontsize=10, fontweight="bold")
    axis.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1])
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _axis(axis, title)


def _resources(axis, title, values, agent_runs, limit, fmt):
    axis.barh(["Baseline", f"Agent mean ({agent_runs} runs)"], values, height=0.48, color=[BASELINE, SHARED])
    for index, value in enumerate(values):
        axis.annotate(fmt.format(value), (value, index), xytext=(6, 0), textcoords="offset points",
                      ha="left", va="center", color=INK, fontsize=10)
    axis.set_xlim(0, limit)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    _axis(axis, title)


def main():
    files = ["baseline_evaluation.json", *(f"agent_evaluation_round_{index}.json" for index in range(1, 4))]
    baseline, *agents = [json.loads((RESULTS / name).read_text(encoding="utf-8")) for name in files]
    reports = [baseline, *agents]
    baseline_cases = baseline["cases"]
    if not baseline_cases or any(
        report["protocol"] != baseline["protocol"]
        or report["evaluated_cases"] != report["planned_cases"]
        or report["evaluated_cases"] != len(baseline_cases)
        or len(report["cases"]) != len(baseline_cases)
        or report["stop_reason"] is not None
        for report in reports
    ):
        raise ValueError("The figure requires complete reports from a single protocol.")
    outcome_fields = ("case_id", "category", "expected_status", "actual_status")
    for report in agents:
        if any(
            any(actual[field] != expected[field] for field in outcome_fields)
            or actual["result"]["interpreted_units"] != expected["result"]["interpreted_units"]
            for expected, actual in zip(baseline_cases, report["cases"])
        ) or any(report["summary"][key] != baseline["summary"][key] for key in SCORES):
            raise ValueError("A shared-outcome chart requires matching outcome and unit results.")

    score_counts = [(baseline["summary"][key]["numerator"], baseline["summary"][key]["denominator"])
                    for key in SCORES]
    category_counts = []
    for key in CATEGORIES:
        group = [case for case in baseline_cases if case["category"] == key]
        category_counts.append((sum(case["scores"]["status_correct"] for case in group), len(group)))

    base_summary = baseline["summary"]
    agent_summaries = [report["summary"] for report in agents]
    elapsed = [base_summary["elapsed_seconds"]["total"],
               fmean(summary["elapsed_seconds"]["total"] for summary in agent_summaries)]
    costs = [base_summary["estimated_cost_usd"], fmean(summary["estimated_cost_usd"] for summary in agent_summaries)]

    figure = Figure(figsize=(11.2, 7.6), layout="constrained", facecolor="white")
    figure.get_layout_engine().set(w_pad=0.14, h_pad=0.10, hspace=0.08)
    axes = figure.subplots(2, 2, gridspec_kw={"height_ratios": [2.45, 1]})
    figure.suptitle(
        f"Cooling benchmark · {len(baseline_cases)} synthetic cases",
        fontsize=17, fontweight="bold", color=INK,
    )
    _scores(axes[0, 0], "Shared accuracy and completion", SCORES.values(), score_counts, show_percentage=True)
    _scores(axes[0, 1], "Shared status accuracy by scenario", CATEGORIES.values(), category_counts, show_percentage=False)
    _resources(axes[1, 0], "Elapsed time per run (seconds)", elapsed, len(agents), max(elapsed) * 1.24, "{:.3f}")
    _resources(axes[1, 1], "Estimated API cost per run (USD)", costs, len(agents), max(costs) * 1.28, "${:.3f}")
    output = RESULTS / "evaluation_comparison.png"
    figure.savefig(output, dpi=170)
    print(f"Saved {output.name}.")


if __name__ == "__main__":
    main()
