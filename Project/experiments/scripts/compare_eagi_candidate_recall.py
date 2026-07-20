from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.eagi import GeometryFullCandidateIndex, GridCoverageCandidateIndex
from data.eagi.candidate_generation import _grid_system, _refinement_times
from data.eagi.coverage import GridCoverageSample, build_coverage_samples
from data.eagi.task_mapping import map_tasks_to_grid
from data.eagi.trajectory import build_subpoint_track
from data.models import Constellation, TaskSet
from data.services.geometry import is_observable
from config import RunConfig
from experiments.run import build_scheduler_config, load_yaml, require_mapping, validate_payload


CandidateKey = tuple[int, int, int]
PairKey = tuple[int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare EAGI coverage candidates against full geometry scanning.",
    )
    parser.add_argument("config", help="Experiment YAML config.")
    parser.add_argument(
        "--output",
        help="Optional JSON output path. Defaults to stdout only.",
    )
    parser.add_argument(
        "--diff-output-prefix",
        help=(
            "Optional CSV output prefix for false-negative and false-positive "
            "candidate samples."
        ),
    )
    parser.add_argument(
        "--diff-limit",
        type=int,
        default=200,
        help="Maximum rows per diff CSV. Use 0 to write all rows.",
    )
    parser.add_argument(
        "--no-limit-per-pair",
        action="store_true",
        help="Disable per satellite-task candidate truncation for both candidate sources.",
    )
    parser.add_argument(
        "--scan-step-s",
        type=int,
        help="Override run.scan_step_s for sensitivity checks.",
    )
    parser.add_argument(
        "--reference-scan-step-s",
        type=int,
        help="Use a different scan step for the full-geometry reference index.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = load_yaml(Path(args.config))
    validate_payload(payload)
    config = build_scheduler_config(payload)
    if args.no_limit_per_pair:
        config = replace(
            config,
            fulfillments=replace(config.fulfillments, limit_per_pair=False),
        )
    if args.scan_step_s is not None:
        config = replace(
            config,
            run=RunConfig(
                horizon_s=config.horizon_s,
                scan_step_s=args.scan_step_s,
            ),
        )

    inputs = require_mapping(payload, "inputs")
    constellation = Constellation.load(ROOT / inputs["constellation"])
    taskset = TaskSet.load(ROOT / inputs["taskset"])

    reference_config = config
    if args.reference_scan_step_s is not None:
        reference_config = replace(
            config,
            run=RunConfig(
                horizon_s=config.horizon_s,
                scan_step_s=args.reference_scan_step_s,
            ),
        )

    reference_started = time.perf_counter()
    reference = GeometryFullCandidateIndex(reference_config).build(
        constellation,
        taskset,
    )
    reference_s = time.perf_counter() - reference_started

    eagi_started = time.perf_counter()
    eagi = GridCoverageCandidateIndex(config).build(constellation, taskset)
    eagi_s = time.perf_counter() - eagi_started

    reference_candidate_map = candidate_map(reference, taskset)
    eagi_candidate_map = candidate_map(eagi, taskset)
    reference_candidates = set(reference_candidate_map)
    eagi_candidates = set(eagi_candidate_map)
    reference_pairs = pair_keys(reference_candidates)
    eagi_pairs = pair_keys(eagi_candidates)
    reference_tasks = task_keys(reference_candidates)
    eagi_tasks = task_keys(eagi_candidates)

    candidate_overlap = reference_candidates & eagi_candidates
    pair_overlap = reference_pairs & eagi_pairs
    task_overlap = reference_tasks & eagi_tasks
    tolerance_s = config.scan_step_s
    reference_temporal_hits = temporal_match_count(
        reference_candidates,
        eagi_candidates,
        tolerance_s=tolerance_s,
    )
    eagi_temporal_hits = temporal_match_count(
        eagi_candidates,
        reference_candidates,
        tolerance_s=tolerance_s,
    )

    false_negative_category_result = false_negative_categories(
        reference_candidates - eagi_candidates,
        eagi_candidates,
        constellation=constellation,
        taskset=taskset,
        config=config,
        tolerance_s=tolerance_s,
    )

    result: dict[str, Any] = {
        "config": str(Path(args.config)),
        "limit_per_pair": config.fulfillments.limit_per_pair,
        "max_per_pair": config.fulfillments.max_per_pair,
        "reference_scan_step_s": reference_config.scan_step_s,
        "eagi_scan_step_s": config.scan_step_s,
        "reference_generation_s": reference_s,
        "eagi_generation_s": eagi_s,
        "reference_candidate_count": len(reference_candidates),
        "eagi_candidate_count": len(eagi_candidates),
        "candidate_overlap_count": len(candidate_overlap),
        "candidate_recall": ratio(len(candidate_overlap), len(reference_candidates)),
        "candidate_precision": ratio(len(candidate_overlap), len(eagi_candidates)),
        "candidate_false_negative_count": len(reference_candidates - eagi_candidates),
        "candidate_false_positive_count": len(eagi_candidates - reference_candidates),
        "temporal_tolerance_s": tolerance_s,
        "temporal_candidate_recall": ratio(
            reference_temporal_hits,
            len(reference_candidates),
        ),
        "temporal_candidate_precision": ratio(
            eagi_temporal_hits,
            len(eagi_candidates),
        ),
        "temporal_candidate_false_negative_count": (
            len(reference_candidates) - reference_temporal_hits
        ),
        "temporal_candidate_false_positive_count": (
            len(eagi_candidates) - eagi_temporal_hits
        ),
        "reference_pair_count": len(reference_pairs),
        "eagi_pair_count": len(eagi_pairs),
        "pair_overlap_count": len(pair_overlap),
        "pair_recall": ratio(len(pair_overlap), len(reference_pairs)),
        "pair_precision": ratio(len(pair_overlap), len(eagi_pairs)),
        "pair_false_negative_count": len(reference_pairs - eagi_pairs),
        "pair_false_positive_count": len(eagi_pairs - reference_pairs),
        "reference_task_count": len(reference_tasks),
        "eagi_task_count": len(eagi_tasks),
        "task_overlap_count": len(task_overlap),
        "task_recall": ratio(len(task_overlap), len(reference_tasks)),
        "task_precision": ratio(len(task_overlap), len(eagi_tasks)),
        "false_negative_categories": false_negative_category_result["categories"],
        "false_negative_missing_task_details": false_negative_category_result[
            "missing_task_details"
        ],
        "reference_stats": reference.stats,
        "eagi_stats": eagi.stats,
    }

    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    if args.diff_output_prefix:
        write_diff_csvs(
            prefix=Path(args.diff_output_prefix),
            reference_candidates=reference_candidate_map,
            eagi_candidates=eagi_candidate_map,
            taskset=taskset,
            limit=args.diff_limit,
        )


def candidate_map(index: Any, taskset: TaskSet) -> dict[CandidateKey, Any]:
    candidates: dict[CandidateKey, Any] = {}
    for task in taskset:
        for candidate in index.candidates_for_task(task.id_):
            candidates[(candidate.satellite_id, candidate.task_id, candidate.start)] = (
                candidate
            )
    return candidates


def pair_keys(candidates: set[CandidateKey]) -> set[PairKey]:
    return {(satellite_id, task_id) for satellite_id, task_id, _ in candidates}


def task_keys(candidates: set[CandidateKey]) -> set[int]:
    return {task_id for _, task_id, _ in candidates}


def temporal_match_count(
    source: set[CandidateKey],
    target: set[CandidateKey],
    *,
    tolerance_s: int,
) -> int:
    target_by_pair: dict[PairKey, list[int]] = {}
    for satellite_id, task_id, start in target:
        target_by_pair.setdefault((satellite_id, task_id), []).append(start)
    for starts in target_by_pair.values():
        starts.sort()

    matched = 0
    for satellite_id, task_id, start in source:
        starts = target_by_pair.get((satellite_id, task_id), [])
        if any(abs(start - target_start) <= tolerance_s for target_start in starts):
            matched += 1
    return matched


def false_negative_categories(
    false_negatives: set[CandidateKey],
    eagi_candidates: set[CandidateKey],
    *,
    constellation: Constellation,
    taskset: TaskSet,
    config: Any,
    tolerance_s: int,
) -> dict[str, dict[str, int]]:
    starts_by_pair: dict[PairKey, list[int]] = {}
    satellites_by_task: dict[int, set[int]] = {}
    for satellite_id, task_id, start in eagi_candidates:
        starts_by_pair.setdefault((satellite_id, task_id), []).append(start)
        satellites_by_task.setdefault(task_id, set()).add(satellite_id)
    for starts in starts_by_pair.values():
        starts.sort()

    categories = {
        "same_pair_time_shift": 0,
        "same_pair_outside_tolerance": 0,
        "same_task_different_satellite": 0,
        "missing_pair": 0,
        "missing_task_or_possible_grid_boundary": 0,
    }
    missing_task_details = {
        "coarse_pair_hit_but_no_refined_candidate": 0,
        "coarse_task_hit_but_no_refined_candidate": 0,
        "possible_grid_boundary_miss": 0,
        "coverage_sampling_or_refinement_phase_miss": 0,
        "unexpected_grid_hit_without_candidate": 0,
    }
    diagnostics = build_false_negative_diagnostics(constellation, taskset, config)
    for satellite_id, task_id, start in false_negatives:
        pair_starts = starts_by_pair.get((satellite_id, task_id), [])
        if any(abs(candidate_start - start) <= tolerance_s for candidate_start in pair_starts):
            categories["same_pair_time_shift"] += 1
        elif pair_starts:
            categories["same_pair_outside_tolerance"] += 1
        elif task_id in satellites_by_task:
            categories["same_task_different_satellite"] += 1
            categories["missing_pair"] += 1
        else:
            categories["missing_task_or_possible_grid_boundary"] += 1
            detail = classify_missing_task_false_negative(
                satellite_id,
                task_id,
                start,
                diagnostics,
                tolerance_s=tolerance_s,
            )
            missing_task_details[detail] += 1
    return {
        "categories": categories,
        "missing_task_details": missing_task_details,
    }


def build_false_negative_diagnostics(
    constellation: Constellation,
    taskset: TaskSet,
    config: Any,
) -> dict[str, Any]:
    grid = _grid_system(config)
    demands = map_tasks_to_grid(taskset, grid)
    task_by_id = {task.id_: task for task in taskset}
    tasks_by_grid: dict[str, list[int]] = {}
    task_grid_ids: dict[int, set[str]] = {}
    for demand in demands.values():
        neighbor_ids = set(
            grid.neighbor_cell_ids(
                demand.grid_id,
                config.eagi.task_neighbor_radius,
            ),
        )
        task_grid_ids[demand.task_id] = neighbor_ids
        for grid_id in neighbor_ids:
            tasks_by_grid.setdefault(grid_id, []).append(demand.task_id)

    coverage_by_satellite: dict[int, list[GridCoverageSample]] = {}
    coarse_pair_times: dict[PairKey, set[int]] = {}
    coarse_tasks: set[int] = set()
    for satellite in constellation.sort():
        track = build_subpoint_track(
            satellite,
            grid,
            config.horizon_s,
            config.scan_step_s,
        )
        coverages = build_coverage_samples(
            satellite,
            grid,
            track,
            max_off_nadir_deg=config.attitude.max_off_nadir_deg,
        )
        coverage_by_satellite[satellite.id_] = coverages
        for coverage in coverages:
            for grid_id in coverage.covered_grid_ids:
                for task_id in tasks_by_grid.get(grid_id, []):
                    task = task_by_id[task_id]
                    if task.sensor_type != satellite.sensor.type_:
                        continue
                    if not (
                        task.release_time
                        <= coverage.time_s
                        <= task.due_time - task.duration
                    ):
                        continue
                    coarse_pair_times.setdefault((satellite.id_, task_id), set()).add(
                        coverage.time_s,
                    )
                    coarse_tasks.add(task_id)

    return {
        "constellation_by_id": dict(constellation.items()),
        "task_by_id": task_by_id,
        "task_grid_ids": task_grid_ids,
        "coverage_by_satellite": coverage_by_satellite,
        "coarse_pair_times": coarse_pair_times,
        "coarse_tasks": coarse_tasks,
        "config": config,
    }


def classify_missing_task_false_negative(
    satellite_id: int,
    task_id: int,
    start: int,
    diagnostics: dict[str, Any],
    *,
    tolerance_s: int,
) -> str:
    pair = (satellite_id, task_id)
    if pair in diagnostics["coarse_pair_times"]:
        return "coarse_pair_hit_but_no_refined_candidate"
    if task_id in diagnostics["coarse_tasks"]:
        return "coarse_task_hit_but_no_refined_candidate"

    config = diagnostics["config"]
    satellite = diagnostics["constellation_by_id"][satellite_id]
    task = diagnostics["task_by_id"][task_id]
    latest = min(task.due_time - task.duration, config.horizon_s)
    task_grid_ids = diagnostics["task_grid_ids"].get(task_id, set())
    geometry_visible_near = False
    grid_intersection_near = False

    for coverage in diagnostics["coverage_by_satellite"].get(satellite_id, []):
        if abs(coverage.time_s - start) > config.scan_step_s + tolerance_s:
            continue
        refinement_times = _refinement_times(
            coverage.time_s,
            task.release_time,
            latest,
            config,
        )
        if not any(abs(refine_time - start) <= tolerance_s for refine_time in refinement_times):
            continue
        if task_grid_ids & set(coverage.covered_grid_ids):
            grid_intersection_near = True
        for refine_time in refinement_times:
            if abs(refine_time - start) > tolerance_s:
                continue
            observable, _ = is_observable(
                satellite,
                task,
                refine_time,
                config.attitude,
            )
            if observable:
                geometry_visible_near = True

    if geometry_visible_near and not grid_intersection_near:
        return "possible_grid_boundary_miss"
    if not geometry_visible_near:
        return "coverage_sampling_or_refinement_phase_miss"
    return "unexpected_grid_hit_without_candidate"


def write_diff_csvs(
    *,
    prefix: Path,
    reference_candidates: dict[CandidateKey, Any],
    eagi_candidates: dict[CandidateKey, Any],
    taskset: TaskSet,
    limit: int,
) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    tasks = {task.id_: task for task in taskset}
    reference_keys = set(reference_candidates)
    eagi_keys = set(eagi_candidates)
    write_diff_csv(
        prefix.with_name(f"{prefix.name}_false_negative.csv"),
        sorted(reference_keys - eagi_keys),
        reference_candidates,
        eagi_keys,
        tasks,
        limit=limit,
    )
    write_diff_csv(
        prefix.with_name(f"{prefix.name}_false_positive.csv"),
        sorted(eagi_keys - reference_keys),
        eagi_candidates,
        reference_keys,
        tasks,
        limit=limit,
    )


def write_diff_csv(
    path: Path,
    keys: list[CandidateKey],
    candidate_lookup: dict[CandidateKey, Any],
    counterpart_keys: set[CandidateKey],
    tasks: dict[int, Any],
    *,
    limit: int,
) -> None:
    rows = keys if limit <= 0 else keys[:limit]
    counterpart_by_pair: dict[PairKey, list[int]] = {}
    for satellite_id, task_id, start in counterpart_keys:
        counterpart_by_pair.setdefault((satellite_id, task_id), []).append(start)
    for starts in counterpart_by_pair.values():
        starts.sort()

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "satellite_id",
                "task_id",
                "start",
                "end",
                "grid_id",
                "task_latitude",
                "task_longitude",
                "release_time",
                "due_time",
                "duration",
                "sensor_type",
                "priority",
                "off_nadir_angle_deg",
                "nearest_counterpart_start",
                "nearest_counterpart_delta_s",
            ],
        )
        writer.writeheader()
        for key in rows:
            candidate = candidate_lookup[key]
            task = tasks[candidate.task_id]
            nearest_start, nearest_delta = nearest_counterpart(
                counterpart_by_pair.get((candidate.satellite_id, candidate.task_id), []),
                candidate.start,
            )
            writer.writerow(
                {
                    "satellite_id": candidate.satellite_id,
                    "task_id": candidate.task_id,
                    "start": candidate.start,
                    "end": candidate.end,
                    "grid_id": candidate.grid_id,
                    "task_latitude": task.coordinate.x,
                    "task_longitude": task.coordinate.y,
                    "release_time": task.release_time,
                    "due_time": task.due_time,
                    "duration": task.duration,
                    "sensor_type": int(task.sensor_type),
                    "priority": task.priority,
                    "off_nadir_angle_deg": candidate.off_nadir_angle_deg,
                    "nearest_counterpart_start": nearest_start,
                    "nearest_counterpart_delta_s": nearest_delta,
                }
            )


def nearest_counterpart(starts: list[int], start: int) -> tuple[int | str, int | str]:
    if not starts:
        return "", ""
    nearest = min(starts, key=lambda candidate_start: abs(candidate_start - start))
    return nearest, abs(nearest - start)


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


if __name__ == "__main__":
    main()
