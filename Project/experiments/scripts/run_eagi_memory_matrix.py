from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.eagi import EagiCoverageAlnsScheduler
from algorithms.metaheuristics.alns import AlnsCandidate, AlnsScheduler
from config import (
    AlgorithmConfig,
    AlnsConfig,
    AttitudeConfig,
    EagiConfig,
    FulfillmentConfig,
    ResourceConfig,
    RunConfig,
    SchedulerConfig,
)
from data.models import Constellation, RuntimeBreakdown, SchedulerResult, TaskSet
from evaluators import evaluate


SourceCandidates = dict[int, list[AlnsCandidate]]


class PrebuiltCandidateAlnsScheduler(AlnsScheduler):
    def __init__(
        self,
        config: SchedulerConfig,
        *,
        candidates_by_task: SourceCandidates,
        candidate_source_stats: dict[str, float | str],
    ) -> None:
        super().__init__(config)
        self._prebuilt_candidates_by_task = candidates_by_task
        self._prebuilt_candidate_source_stats = candidate_source_stats

    def _build_candidates(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> SourceCandidates:
        self._candidate_source_stats = dict(self._prebuilt_candidate_source_stats)
        return self._prebuilt_candidates_by_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run memory-constrained full/simple/H3 ALNS matrix with reused candidates.",
    )
    parser.add_argument(
        "--task-counts",
        nargs="+",
        type=int,
        default=[5000, 10000],
        help="EAGI realistic task counts to run.",
    )
    parser.add_argument(
        "--satellite-counts",
        nargs="+",
        type=int,
        default=[10],
        help="EAGI constellation sizes to run.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["full", "simple", "h3"],
        default=["full", "simple", "h3"],
        help="Candidate sources to compare.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir(),
    )
    parser.add_argument(
        "--taskset-pattern",
        default="data/benchmark/EAGI/taskset_{task_count}_realistic.json",
        help="Taskset path pattern relative to repo root.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--capacity-ratios",
        nargs=3,
        type=float,
        default=[0.91, 0.78, 0.65],
        metavar=("LIGHT", "MEDIUM", "TIGHT"),
    )
    parser.add_argument(
        "--memory-levels",
        nargs="+",
        choices=["no_memory", "light", "medium", "tight"],
        default=["no_memory", "light", "medium", "tight"],
        help="Memory levels to run after automatic capacity calibration.",
    )
    return parser.parse_args()


def default_output_dir() -> Path:
    today = date.today()
    return (
        ROOT
        / "outputs"
        / f"{today.year}.{today.month}.{today.day}"
        / "analysis"
        / "eagi_memory_constraint"
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.output_dir / "memory_matrix_results.csv"
    rows: list[dict[str, Any]] = read_existing_rows(csv_path)
    for task_count in args.task_counts:
        for satellite_count in args.satellite_counts:
            rows.extend(run_case(task_count, satellite_count, args, rows))
            rows = dedupe_rows(rows)

    write_csv(csv_path, rows)
    write_json(args.output_dir / "memory_matrix_results.json", rows)
    write_markdown(args.output_dir / "summary.md", rows)


def run_case(
    task_count: int,
    satellite_count: int,
    args: argparse.Namespace,
    all_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    constellation_path = f"data/benchmark/EAGI/constellation_{satellite_count}.json"
    taskset_path = args.taskset_pattern.format(task_count=task_count)
    constellation = Constellation.load(ROOT / constellation_path)
    taskset = TaskSet.load(ROOT / taskset_path)

    built: dict[str, tuple[SourceCandidates, dict[str, float | str], float]] = {}
    for source in args.sources:
        config = source_config(
            source=source,
            memory_capacity=0.0,
            seed=args.seed,
            iterations=args.iterations,
        )
        candidates, stats, generation_s = load_or_build_source_candidates(
            source,
            config,
            constellation,
            taskset,
            output_dir=args.output_dir,
            task_count=task_count,
            satellite_count=satellite_count,
        )
        built[source] = (candidates, stats, generation_s)
        print(
            f"built {source} candidates for {satellite_count}sat {task_count}: "
            f"{sum(len(items) for items in candidates.values())} candidates "
            f"in {built[source][2]:.2f}s",
            flush=True,
        )

    rows = []
    if "full" not in built:
        raise ValueError("full source is required to calibrate memory capacities")
    full_no_memory = maybe_run_one(
        rows,
        all_rows,
        args.output_dir,
        task_count=task_count,
        satellite_count=satellite_count,
        source="full",
        level="no_memory",
        memory_capacity=0.0,
        generation_s=built["full"][2],
        candidates_by_task=built["full"][0],
        candidate_source_stats=built["full"][1],
        constellation=constellation,
        taskset=taskset,
        seed=args.seed,
        iterations=args.iterations,
        enabled=True,
    )

    max_used = float(full_no_memory["memory_max_satellite_used"])
    level_capacities = {
        "light": max_used * args.capacity_ratios[0],
        "medium": max_used * args.capacity_ratios[1],
        "tight": max_used * args.capacity_ratios[2],
    }
    if "no_memory" in args.memory_levels:
        for source in args.sources:
            if source == "full":
                continue
            maybe_run_one(
                rows,
                all_rows,
                args.output_dir,
                task_count=task_count,
                satellite_count=satellite_count,
                source=source,
                level="no_memory",
                memory_capacity=0.0,
                generation_s=built[source][2],
                candidates_by_task=built[source][0],
                candidate_source_stats=built[source][1],
                constellation=constellation,
                taskset=taskset,
                seed=args.seed,
                iterations=args.iterations,
                enabled=True,
            )

    for level, capacity in level_capacities.items():
        if level not in args.memory_levels:
            continue
        for source in args.sources:
            maybe_run_one(
                rows,
                all_rows,
                args.output_dir,
                task_count=task_count,
                satellite_count=satellite_count,
                source=source,
                level=level,
                memory_capacity=capacity,
                generation_s=built[source][2],
                candidates_by_task=built[source][0],
                candidate_source_stats=built[source][1],
                constellation=constellation,
                taskset=taskset,
                seed=args.seed,
                iterations=args.iterations,
                enabled=True,
            )
    return rows


def maybe_run_one(
    rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    output_dir: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    row = run_one(**{k: v for k, v in kwargs.items() if k != "enabled"})
    rows.append(row)
    write_csv(output_dir / "memory_matrix_results.csv", [*all_rows, *rows])
    write_json(output_dir / "memory_matrix_results.json", [*all_rows, *rows])
    write_markdown(output_dir / "summary.md", [*all_rows, *rows])
    return row


def load_or_build_source_candidates(
    source: str,
    config: SchedulerConfig,
    constellation: Constellation,
    taskset: TaskSet,
    *,
    output_dir: Path,
    task_count: int,
    satellite_count: int,
) -> tuple[SourceCandidates, dict[str, float | str], float]:
    cache_path = (
        output_dir
        / "candidate_cache"
        / f"{satellite_count}sat_{task_count}task_{source}.pkl"
    )
    if cache_path.exists():
        with cache_path.open("rb") as file:
            payload = pickle.load(file)
        return payload["candidates"], payload["stats"], float(payload["generation_s"])

    started = time.perf_counter()
    candidates, stats = build_source_candidates(
        source,
        config,
        constellation,
        taskset,
    )
    generation_s = time.perf_counter() - started
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as file:
        pickle.dump(
            {
                "candidates": candidates,
                "stats": stats,
                "generation_s": generation_s,
            },
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return candidates, stats, generation_s


def build_source_candidates(
    source: str,
    config: SchedulerConfig,
    constellation: Constellation,
    taskset: TaskSet,
) -> tuple[SourceCandidates, dict[str, float | str]]:
    if source == "full":
        scheduler = AlnsScheduler(config)
    else:
        scheduler = EagiCoverageAlnsScheduler(config)
    candidates = scheduler._build_candidates(constellation, taskset)
    stats = dict(getattr(scheduler, "_candidate_source_stats", {}))
    return candidates, stats


def run_one(
    *,
    task_count: int,
    satellite_count: int,
    source: str,
    level: str,
    memory_capacity: float,
    generation_s: float,
    candidates_by_task: SourceCandidates,
    candidate_source_stats: dict[str, float | str],
    constellation: Constellation,
    taskset: TaskSet,
    seed: int,
    iterations: int,
) -> dict[str, Any]:
    config = source_config(
        source=source,
        memory_capacity=memory_capacity,
        seed=seed,
        iterations=iterations,
    )
    scheduler = PrebuiltCandidateAlnsScheduler(
        config,
        candidates_by_task=candidates_by_task,
        candidate_source_stats=candidate_source_stats,
    )
    started = time.perf_counter()
    raw = scheduler.run(constellation, taskset)
    execution_s = time.perf_counter() - started
    result = SchedulerResult(
        schedule=raw.schedule,
        stats=raw.stats,
        diagnostics=raw.diagnostics,
        runtime=RuntimeBreakdown(
            total_s=generation_s + raw.runtime.scheduler_search_s,
            fulfillment_generation_s=generation_s,
            scheduler_search_s=raw.runtime.scheduler_search_s,
        ),
    )
    metrics = evaluate(result.schedule, taskset, constellation)
    metrics["execution_time_s"] = generation_s + raw.runtime.scheduler_search_s
    stats = result.stats

    row = {
        "task_count": task_count,
        "num_satellites": satellite_count,
        "source": source,
        "memory_level": level,
        "memory_capacity": memory_capacity,
        "completed": metrics["num_completed"],
        "priority_score": metrics["priority_score"],
        "PCR": metrics["PCR"],
        "generation_s": result.runtime.fulfillment_generation_s,
        "search_s": result.runtime.scheduler_search_s,
        "total_s": result.runtime.total_s,
        "scheduler_execution_s": execution_s,
        "candidate_count": stats.get("alns_candidate_count", 0.0),
        "feasible_task_count": stats.get("alns_feasible_task_count", 0.0),
        "geometry_checks": stats.get("eagi_geometry_check_count", ""),
        "memory_used": stats.get("alns_memory_total_used", 0.0),
        "memory_max_satellite_used": stats.get("alns_memory_max_satellite_used", 0.0),
        "memory_utilization": stats.get("alns_memory_utilization", 0.0),
        "memory_violation_count": stats.get("alns_memory_violation_count", 0.0),
    }
    print(
        f"{row['num_satellites']}sat {task_count} {source} {level}: "
        f"completed={row['completed']:.0f} "
        f"score={row['priority_score']:.0f} cap={memory_capacity:.1f} "
        f"util={float(row['memory_utilization']):.3f} "
        f"viol={row['memory_violation_count']}",
        flush=True,
    )
    return row


def source_config(
    *,
    source: str,
    memory_capacity: float,
    seed: int,
    iterations: int,
) -> SchedulerConfig:
    eagi = EagiConfig()
    scan_step_s = 60
    if source == "simple":
        scan_step_s = 300
        eagi = EagiConfig(
            backend="simple",
            resolution_deg=2.0,
            task_neighbor_radius=0,
            candidate_refinement_step_s=60,
            candidate_refinement_window_s=150,
        )
    elif source == "h3":
        scan_step_s = 300
        eagi = EagiConfig(
            backend="h3",
            h3_resolution=2,
            h3_coverage_ring_extra=0,
            task_neighbor_radius=0,
            candidate_refinement_step_s=60,
            candidate_refinement_window_s=150,
        )
    elif source != "full":
        raise ValueError(f"unknown source: {source}")

    return SchedulerConfig(
        run=RunConfig(horizon_s=86400, scan_step_s=scan_step_s),
        attitude=AttitudeConfig(
            max_off_nadir_deg=30.0,
            max_slew_rate_deg_s=1.0,
            settling_time_s=0.0,
            initial_slew_from_nadir=False,
        ),
        resources=ResourceConfig(memory_capacity_per_satellite=memory_capacity),
        fulfillments=FulfillmentConfig(max_per_pair=3, limit_per_pair=False),
        algorithms=AlgorithmConfig(
            eagi=eagi,
            alns=AlnsConfig(
                iterations=iterations,
                removal_fraction=0.15,
                segment_size=25,
                reaction_factor=0.5,
                annealing_coefficient=0.995,
                seed=seed,
            ),
        ),
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_existing_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [dict(row) for row in csv.DictReader(file)]


def dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[int, int, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (
            int(float(row["task_count"])),
            int(float(row.get("num_satellites", 10))),
            str(row["source"]),
            str(row["memory_level"]),
        )
        by_key[key] = row
    return [by_key[key] for key in sorted(by_key)]


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# EAGI Memory-Constrained Scheduling Matrix",
        "",
        "| Satellites | Tasks | Source | Memory | Capacity | Completed | Score | Gen(s) | Search(s) | Mem Used | Util | Viol |",
        "| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{int(float(row.get('num_satellites', 10)))} | "
            f"{int(row['task_count'])} | {row['source']} | {row['memory_level']} | "
            f"{float(row['memory_capacity']):.1f} | {float(row['completed']):.0f} | "
            f"{float(row['priority_score']):.0f} | {float(row['generation_s']):.2f} | "
            f"{float(row['search_s']):.2f} | {float(row['memory_used']):.1f} | "
            f"{float(row['memory_utilization']):.3f} | "
            f"{float(row['memory_violation_count']):.0f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
