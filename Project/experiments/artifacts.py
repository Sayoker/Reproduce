from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from evaluators import METRIC_KEYS


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_fields = ["algorithm", *METRIC_KEYS]
    extra_fields = sorted({key for row in rows for key in row} - set(base_fields))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*base_fields, *extra_fields])
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    algorithms = [row["algorithm"] for row in rows]
    metrics = [
        "num_tasks",
        "num_completed",
        "CR",
        "WCR",
        "TAT",
        "PC",
        "execution_time_s",
        "duplicate_task_count",
        "satellite_utilization",
    ]
    def values_for(metric: str) -> list[float]:
        return [float(row[metric]) for row in rows]

    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(3, 3, figsize=(18, 10))
    for axis, metric in zip(axes.flatten(), metrics):
        values = values_for(metric)
        axis.bar(algorithms, values, color="#4c78a8", edgecolor="#26394d")
        axis.set_title(metric)
        axis.tick_params(axis="x", labelrotation=25)
        if metric in {"CR", "WCR", "satellite_utilization"}:
            axis.set_ylim(0, 1)
    fig.suptitle("Metric comparison", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
