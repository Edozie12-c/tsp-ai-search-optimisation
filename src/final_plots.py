"""Rebuild Step 5 report-ready visualisations from archived experiment CSVs.

Run from project root: python -m src.final_plots
No optimisation trials are rerun when generating charts.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Configure noninteractive backend before pyplot.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.tsp import load_cities  # noqa: E402


COLORS = {"SA": "C0", "GA": "C1"}
PLOT_SETTINGS = {"figure.figsize": (8.8, 5.3), "axes.grid": True,
                 "grid.alpha": 0.22, "axes.spines.top": False,
                 "axes.spines.right": False, "savefig.dpi": 165,
                 "font.size": 11}


def _finish(out: Path) -> None:
    """Save and clear the current plot with nonclipped labels."""
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def make_figures(
    project_root: Path, output_dir: Path | None = None
) -> list[Path]:
    """Generate comparative figures from verified final trial records."""
    output_dir = output_dir or project_root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = project_root / "results" / "final"
    runs = pd.read_csv(results / "final_runs.csv")
    summaries = pd.read_csv(results / "final_summary.csv")
    comparisons = pd.read_csv(results / "final_statistics.csv")
    history = pd.read_csv(results / "final_convergence.csv")
    cities = load_cities(project_root / "data" / "cities.csv")
    created = []

    with plt.rc_context(PLOT_SETTINGS):
        fig, ax = plt.subplots()
        sizes = np.array([10, 20, 30, 40, 50])
        for alg in ("SA", "GA"):
            table = summaries.loc[summaries.algorithm == alg].sort_values(
                "city_count"
            )
            ax.errorbar(
                table.city_count, table.mean_route, yerr=table.std_route,
                marker="o", capsize=5, label=alg, color=COLORS[alg])
        ax.set(
            xlabel="Number of cities",
            ylabel="Best route length (coordinate units)",
            title="Final solution quality across TSP instance sizes",
            xticks=sizes,
        )
        ax.legend(title="Algorithm")
        output = output_dir / "final_quality_scalability.png"
        _finish(output)
        created.append(output)

        fig, ax = plt.subplots()
        for alg in ("SA", "GA"):
            table = summaries.loc[summaries.algorithm == alg].sort_values(
                "city_count"
            )
            ax.errorbar(table.city_count, table.mean_runtime_s,
                        yerr=table.std_runtime_s,
                        capsize=5, marker="o", label=alg, color=COLORS[alg])
        ax.set(
            xlabel="Number of cities",
            ylabel="Elapsed time per run (seconds)",
            title="Runtime at 12,000 objective evaluations",
            xticks=sizes,
        )
        ax.legend(title="Algorithm")
        output = output_dir / "final_runtime_scalability.png"
        _finish(output)
        created.append(output)

        fig, ax = plt.subplots()
        for alg in ("SA", "GA"):
            table = summaries.loc[summaries.algorithm == alg].sort_values(
                "city_count"
            )
            ax.plot(
                table.city_count, table.std_route, "o-",
                label=alg, color=COLORS[alg]
            )
        ax.set(
            xlabel="Number of cities",
            ylabel="Sample SD of best route length (coordinate units)",
            title="Variation across 30 trials at each size",
            xticks=sizes,
        )
        ax.legend(title="Algorithm")
        output = output_dir / "final_robustness_scalability.png"
        _finish(output)
        created.append(output)

        fig, ax = plt.subplots()
        plot_data = [
            runs.loc[
                (runs.city_count == 50) & (runs.algorithm == alg),
                "best_distance",
            ].to_numpy()
            for alg in ("SA", "GA")
        ]
        ax.boxplot(
            plot_data, tick_labels=["SA", "GA"], showmeans=True,
            meanprops={
                "marker": "D", "markerfacecolor": "white",
                "markeredgecolor": "black",
            },
        )
        ax.set(ylabel="Best route length (coordinate units)",
               title="50-city route quality distribution (30 trials each)")
        output = output_dir / "final_50_city_quality_boxplot.png"
        _finish(output)
        created.append(output)

        for size in (30, 50):
            fig, ax = plt.subplots()
            for alg in ("SA", "GA"):
                table = history.loc[
                    (history.city_count == size)
                    & (history.algorithm == alg)
                ]
                aligned = (
                    table.groupby("evaluations")["best_distance"]
                    .agg(["mean", "std"]).reset_index()
                )
                ax.plot(aligned.evaluations, aligned["mean"], label=alg,
                        color=COLORS[alg], linewidth=2)
                ax.fill_between(aligned.evaluations,
                                aligned["mean"] - aligned["std"],
                                aligned["mean"] + aligned["std"],
                                color=COLORS[alg], alpha=0.13)
            ax.set(xlabel="Cumulative full-route objective evaluations",
                   ylabel="Mean best-so-far route length (coordinate units)",
                   title=f"{size}-city convergence: mean ± 1 SD, 30 runs",
                   xlim=(0, 12000))
            ax.legend(title="Algorithm")
            output = output_dir / f"final_convergence_{size}.png"
            _finish(output)
            created.append(output)

        fig, ax = plt.subplots()
        ax.axhline(0, linestyle="--", linewidth=1, color="0.4")
        x = comparisons["city_count"].to_numpy()
        diff = comparisons["difference_ga_minus_sa"].to_numpy()
        ax.errorbar(x, diff,
                    yerr=[diff - comparisons["welch_ci95_low"].to_numpy(),
                          comparisons["welch_ci95_high"].to_numpy() - diff],
                    fmt="o", capsize=6, color="C2")
        ax.set(
            xlabel="Number of cities",
            ylabel="Mean GA − SA distance (coordinate units)",
            title="Quality gap with 95% Welch confidence intervals",
            xticks=sizes,
        )
        output = output_dir / "final_quality_difference_ci.png"
        _finish(output)
        created.append(output)

        for alg in ("SA", "GA"):
            best_route_path = results / f"best_route_{alg.lower()}_50.csv"
            with best_route_path.open(newline="", encoding="utf-8") as file:
                closed_names = [row["City"] for row in csv.DictReader(file)]
            by_name = {city.name: city for city in cities}
            xc = [by_name[name].x for name in closed_names]
            yc = [by_name[name].y for name in closed_names]
            fig, ax = plt.subplots(figsize=(7.2, 6.3))
            ax.plot(xc, yc, "-", linewidth=1.5, color=COLORS[alg])
            ax.scatter(xc[:-1], yc[:-1], s=24, color=COLORS[alg], zorder=2)
            ax.scatter(
                [xc[0]], [yc[0]], s=160,
                marker="*", color="C2", zorder=4
            )
            ax.annotate("Start/finish: City_1", (xc[0], yc[0]), xytext=(5, 8),
                        textcoords="offset points", fontsize=10)
            best = runs.loc[
                (runs.city_count == 50) & (runs.algorithm == alg),
                "best_distance",
            ].min()
            ax.set(
                xlabel="X coordinate", ylabel="Y coordinate",
                aspect="equal",
                title=f"Best observed 50-city {alg}: {best:.2f} units",
            )
            output = output_dir / f"final_best_route_{alg.lower()}_50.png"
            _finish(output)
            created.append(output)

    return created


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    outputs = make_figures(args.root)
    print("\n".join(str(x) for x in outputs))


if __name__ == "__main__":
    main()
