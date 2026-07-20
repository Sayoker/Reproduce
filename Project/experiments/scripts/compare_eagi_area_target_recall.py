from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import SchedulerConfig
from data.eagi.coverage import GridCoverageSample, build_coverage_samples
from data.eagi.h3_grid import H3GridSystem
from data.eagi.simple_grid import SimpleGridSystem
from data.eagi.trajectory import build_subpoint_track
from data.models import Constellation, Coordinate, SensorType, Task
from data.services.geometry import is_observable
from experiments.run import build_scheduler_config, load_yaml, require_mapping, validate_payload


@dataclass(frozen=True)
class AreaTarget:
    target_id: int
    center: Coordinate
    radius_deg: float
    release_time: int
    due_time: int
    duration: int
    sensor_type: SensorType
    memory_required: float
    priority: float
    sample_tasks: tuple[Task, ...]
    grid_ids: frozenset[str]


@dataclass(frozen=True)
class AreaCandidate:
    satellite_id: int
    target_id: int
    start: int
    coverage_fraction: float


@dataclass(frozen=True)
class CandidateResult:
    candidates: dict[tuple[int, int, int], AreaCandidate]
    generation_s: float
    area_point_check_count: int
    coarse_intersection_count: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare traditional full area-target geometry scanning against "
            "EAGI area-grid coarse filtering and EAGI local refinement."
        ),
    )
    parser.add_argument("config", help="EAGI experiment YAML config.")
    parser.add_argument(
        "--area-targets",
        default="data/benchmark/EAGI/area_targets_300_radius1p5.json",
    )
    parser.add_argument("--sample-rings", type=int, default=2)
    parser.add_argument("--sample-directions", type=int, default=8)
    parser.add_argument("--coverage-threshold", type=float, default=0.1)
    parser.add_argument("--output-dir", default="outputs/eagi_area_target_comparison")
    parser.add_argument("--name", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = load_yaml(Path(args.config))
    validate_payload(payload)
    config = build_scheduler_config(payload)
    inputs = require_mapping(payload, "inputs")
    constellation = Constellation.load(ROOT / inputs["constellation"])
    grid = grid_system(config)
    targets = load_area_targets(
        ROOT / args.area_targets,
        grid,
        sample_rings=args.sample_rings,
        sample_directions=args.sample_directions,
    )

    reference = traditional_full_area_scan(
        constellation,
        targets,
        config,
        coverage_threshold=args.coverage_threshold,
    )

    coverage_started = time.perf_counter()
    coverage_samples = build_all_coverage_samples(constellation, grid, config)
    coverage_generation_s = time.perf_counter() - coverage_started

    eagi_coarse = eagi_area_coarse(
        targets,
        coverage_samples,
        coverage_threshold=args.coverage_threshold,
    )
    eagi_refined = eagi_area_refined(
        constellation,
        targets,
        eagi_coarse.candidates,
        config,
        coverage_threshold=args.coverage_threshold,
    )

    result = {
        "config": str(Path(args.config)),
        "area_targets": args.area_targets,
        "backend": config.eagi.backend,
        "resolution_deg": config.eagi.resolution_deg,
        "h3_resolution": config.eagi.h3_resolution,
        "scan_step_s": config.scan_step_s,
        "horizon_s": config.horizon_s,
        "target_count": len(targets),
        "area_sample_count": len(targets[0].sample_tasks) if targets else 0,
        "coverage_threshold": args.coverage_threshold,
        "coverage_generation_s": coverage_generation_s,
        "coverage_sample_count": len(coverage_samples),
        "traditional_full": result_summary(reference),
        "eagi_coarse": {
            **result_summary(eagi_coarse),
            **comparison_summary(
                reference.candidates,
                eagi_coarse.candidates,
                tolerance_s=config.scan_step_s,
            ),
        },
        "eagi_refined": {
            **result_summary(eagi_refined),
            **comparison_summary(
                reference.candidates,
                eagi_refined.candidates,
                tolerance_s=config.scan_step_s,
            ),
        },
        "speedup_coarse_vs_traditional": ratio(
            reference.generation_s,
            eagi_coarse.generation_s + coverage_generation_s,
        ),
        "speedup_refined_vs_traditional": ratio(
            reference.generation_s,
            eagi_refined.generation_s + eagi_coarse.generation_s + coverage_generation_s,
        ),
        "mean_area_cell_count": mean(len(target.grid_ids) for target in targets),
        "max_area_cell_count": max((len(target.grid_ids) for target in targets), default=0),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or f"{payload['name']}_area_compare"
    (output_dir / f"{stem}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_candidate_summary_csv(
        output_dir / f"{stem}_candidates.csv",
        reference.candidates,
        eagi_coarse.candidates,
        eagi_refined.candidates,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def grid_system(config: SchedulerConfig) -> Any:
    if config.eagi.backend == "simple":
        return SimpleGridSystem(config.eagi.resolution_deg)
    if config.eagi.backend == "h3":
        return H3GridSystem(
            config.eagi.h3_resolution,
            coverage_ring_extra=config.eagi.h3_coverage_ring_extra,
        )
    raise ValueError(f"unsupported EAGI backend: {config.eagi.backend}")


def load_area_targets(
    path: Path,
    grid: Any,
    *,
    sample_rings: int,
    sample_directions: int,
) -> list[AreaTarget]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    targets: list[AreaTarget] = []
    for item in payload:
        target_id = int(item["id"])
        center = Coordinate(*item["center_coordinate"])
        radius_deg = float(item["area_radius_deg"])
        sensor_type = SensorType(item["sensor_type"])
        sample_coordinates = area_sample_coordinates(
            center,
            radius_deg,
            rings=sample_rings,
            directions=sample_directions,
        )
        targets.append(
            AreaTarget(
                target_id=target_id,
                center=center,
                radius_deg=radius_deg,
                release_time=int(item["release_time"]),
                due_time=int(item["due_time"]),
                duration=int(item["duration"]),
                sensor_type=sensor_type,
                memory_required=float(item.get("memory_required", 0.0)),
                priority=float(item.get("priority", 1.0)),
                sample_tasks=tuple(
                    Task(
                        id_=target_id * 1000 + sample_index,
                        release_time=int(item["release_time"]),
                        due_time=int(item["due_time"]),
                        duration=int(item["duration"]),
                        coordinate=coordinate,
                        sensor_type=sensor_type,
                        memory_required=float(item.get("memory_required", 0.0)),
                        priority=float(item.get("priority", 1.0)),
                    )
                    for sample_index, coordinate in enumerate(sample_coordinates)
                ),
                grid_ids=frozenset(
                    cell.id_ for cell in grid.cells_within_radius(center, radius_deg)
                ),
            ),
        )
    return targets


def area_sample_coordinates(
    center: Coordinate,
    radius_deg: float,
    *,
    rings: int,
    directions: int,
) -> list[Coordinate]:
    coordinates = [center]
    bounded_rings = max(1, rings)
    bounded_directions = max(4, directions)
    for ring in range(1, bounded_rings + 1):
        distance_deg = radius_deg * ring / bounded_rings
        for direction in range(bounded_directions):
            bearing_rad = 2.0 * math.pi * direction / bounded_directions
            coordinates.append(offset_coordinate(center, distance_deg, bearing_rad))
    return coordinates


def offset_coordinate(
    center: Coordinate,
    distance_deg: float,
    bearing_rad: float,
) -> Coordinate:
    lat_rad = math.radians(center.x)
    lon_rad = math.radians(center.y)
    angular_distance = math.radians(distance_deg)

    sin_lat = (
        math.sin(lat_rad) * math.cos(angular_distance)
        + math.cos(lat_rad) * math.sin(angular_distance) * math.cos(bearing_rad)
    )
    new_lat = math.asin(max(-1.0, min(1.0, sin_lat)))
    new_lon = lon_rad + math.atan2(
        math.sin(bearing_rad) * math.sin(angular_distance) * math.cos(lat_rad),
        math.cos(angular_distance) - math.sin(lat_rad) * math.sin(new_lat),
    )
    return Coordinate(
        math.degrees(new_lat),
        ((math.degrees(new_lon) + 180.0) % 360.0) - 180.0,
    )


def traditional_full_area_scan(
    constellation: Constellation,
    targets: list[AreaTarget],
    config: SchedulerConfig,
    *,
    coverage_threshold: float,
) -> CandidateResult:
    started = time.perf_counter()
    candidates: dict[tuple[int, int, int], AreaCandidate] = {}
    area_point_check_count = 0
    for satellite in constellation.sort():
        for target in targets:
            if satellite.sensor.type_ != target.sensor_type:
                continue
            latest = min(target.due_time - target.duration, config.horizon_s)
            if target.release_time > latest:
                continue
            for time_s in range(target.release_time, latest + 1, config.scan_step_s):
                fraction, checks = area_coverage_fraction(
                    satellite,
                    target,
                    time_s,
                    config,
                )
                area_point_check_count += checks
                if fraction >= coverage_threshold:
                    candidates[(satellite.id_, target.target_id, time_s)] = AreaCandidate(
                        satellite_id=satellite.id_,
                        target_id=target.target_id,
                        start=time_s,
                        coverage_fraction=fraction,
                    )
    return CandidateResult(
        candidates=candidates,
        generation_s=time.perf_counter() - started,
        area_point_check_count=area_point_check_count,
    )


def build_all_coverage_samples(
    constellation: Constellation,
    grid: Any,
    config: SchedulerConfig,
) -> list[GridCoverageSample]:
    samples: list[GridCoverageSample] = []
    for satellite in constellation.sort():
        track = build_subpoint_track(
            satellite,
            grid,
            config.horizon_s,
            config.scan_step_s,
        )
        samples.extend(
            build_coverage_samples(
                satellite,
                grid,
                track,
                max_off_nadir_deg=config.attitude.max_off_nadir_deg,
            ),
        )
    return samples


def eagi_area_coarse(
    targets: list[AreaTarget],
    coverage_samples: list[GridCoverageSample],
    *,
    coverage_threshold: float,
) -> CandidateResult:
    started = time.perf_counter()
    targets_by_cell: dict[str, list[AreaTarget]] = {}
    for target in targets:
        for grid_id in target.grid_ids:
            targets_by_cell.setdefault(grid_id, []).append(target)

    candidates: dict[tuple[int, int, int], AreaCandidate] = {}
    coarse_intersection_count = 0
    for coverage in coverage_samples:
        matched_targets: dict[int, AreaTarget] = {}
        for grid_id in coverage.covered_grid_ids:
            for target in targets_by_cell.get(grid_id, []):
                matched_targets[target.target_id] = target
        for target in matched_targets.values():
            if not target.release_time <= coverage.time_s <= target.due_time - target.duration:
                continue
            overlap_count = len(target.grid_ids & coverage.covered_grid_ids)
            fraction = ratio(overlap_count, len(target.grid_ids))
            if fraction >= coverage_threshold:
                coarse_intersection_count += 1
                candidates[(coverage.satellite_id, target.target_id, coverage.time_s)] = (
                    AreaCandidate(
                        satellite_id=coverage.satellite_id,
                        target_id=target.target_id,
                        start=coverage.time_s,
                        coverage_fraction=fraction,
                    )
                )
    return CandidateResult(
        candidates=candidates,
        generation_s=time.perf_counter() - started,
        area_point_check_count=0,
        coarse_intersection_count=coarse_intersection_count,
    )


def eagi_area_refined(
    constellation: Constellation,
    targets: list[AreaTarget],
    coarse_candidates: dict[tuple[int, int, int], AreaCandidate],
    config: SchedulerConfig,
    *,
    coverage_threshold: float,
) -> CandidateResult:
    started = time.perf_counter()
    satellites = dict(constellation.items())
    targets_by_id = {target.target_id: target for target in targets}
    candidates: dict[tuple[int, int, int], AreaCandidate] = {}
    area_point_check_count = 0
    for satellite_id, target_id, time_s in sorted(coarse_candidates):
        satellite = satellites[satellite_id]
        target = targets_by_id[target_id]
        latest = min(target.due_time - target.duration, config.horizon_s)
        for refine_time_s in refinement_times(
            time_s,
            target.release_time,
            latest,
            config,
        ):
            key = (satellite_id, target_id, refine_time_s)
            if key in candidates:
                continue
            fraction, checks = area_coverage_fraction(
                satellite,
                target,
                refine_time_s,
                config,
            )
            area_point_check_count += checks
            if fraction >= coverage_threshold:
                candidates[key] = AreaCandidate(
                    satellite_id=satellite_id,
                    target_id=target_id,
                    start=refine_time_s,
                    coverage_fraction=fraction,
                )
    return CandidateResult(
        candidates=candidates,
        generation_s=time.perf_counter() - started,
        area_point_check_count=area_point_check_count,
        coarse_intersection_count=len(coarse_candidates),
    )


def refinement_times(
    coarse_time_s: int,
    earliest: int,
    latest: int,
    config: SchedulerConfig,
) -> list[int]:
    step_s = config.eagi.candidate_refinement_step_s
    if step_s <= 0:
        return [coarse_time_s] if earliest <= coarse_time_s <= latest else []

    window_s = refinement_window_s(config)
    start = max(earliest, coarse_time_s - window_s)
    end = min(latest, coarse_time_s + window_s)
    if start > end:
        return []

    offset = (start - earliest) % step_s
    first = start if offset == 0 else start + (step_s - offset)
    if first > end:
        return []
    return list(range(first, end + 1, step_s))


def refinement_window_s(config: SchedulerConfig) -> int:
    configured = config.eagi.candidate_refinement_window_s
    if configured > 0:
        return configured
    if config.eagi.candidate_refinement_step_s > 0:
        return max(1, config.scan_step_s // 2)
    return 0


def area_coverage_fraction(
    satellite: Any,
    target: AreaTarget,
    time_s: int,
    config: SchedulerConfig,
) -> tuple[float, int]:
    covered = 0
    for sample_task in target.sample_tasks:
        observable, _ = is_observable(satellite, sample_task, time_s, config.attitude)
        if observable:
            covered += 1
    return ratio(covered, len(target.sample_tasks)), len(target.sample_tasks)


def result_summary(result: CandidateResult) -> dict[str, float | int]:
    keys = set(result.candidates)
    targets = {target_id for _, target_id, _ in keys}
    pairs = {(satellite_id, target_id) for satellite_id, target_id, _ in keys}
    return {
        "generation_s": result.generation_s,
        "candidate_count": len(keys),
        "target_with_candidate_count": len(targets),
        "pair_count": len(pairs),
        "area_point_check_count": result.area_point_check_count,
        "coarse_intersection_count": result.coarse_intersection_count,
    }


def comparison_summary(
    reference: dict[tuple[int, int, int], AreaCandidate],
    candidate: dict[tuple[int, int, int], AreaCandidate],
    *,
    tolerance_s: int,
) -> dict[str, float | int]:
    reference_keys = set(reference)
    candidate_keys = set(candidate)
    overlap = reference_keys & candidate_keys
    reference_targets = {target_id for _, target_id, _ in reference_keys}
    candidate_targets = {target_id for _, target_id, _ in candidate_keys}
    target_overlap = reference_targets & candidate_targets
    reference_temporal_hits = temporal_match_count(
        reference_keys,
        candidate_keys,
        tolerance_s=tolerance_s,
    )
    candidate_temporal_hits = temporal_match_count(
        candidate_keys,
        reference_keys,
        tolerance_s=tolerance_s,
    )
    return {
        "candidate_overlap_count": len(overlap),
        "candidate_recall": ratio(len(overlap), len(reference_keys)),
        "candidate_precision": ratio(len(overlap), len(candidate_keys)),
        "candidate_false_negative_count": len(reference_keys - candidate_keys),
        "candidate_false_positive_count": len(candidate_keys - reference_keys),
        "temporal_tolerance_s": tolerance_s,
        "temporal_candidate_recall": ratio(reference_temporal_hits, len(reference_keys)),
        "temporal_candidate_precision": ratio(
            candidate_temporal_hits,
            len(candidate_keys),
        ),
        "temporal_candidate_false_negative_count": (
            len(reference_keys) - reference_temporal_hits
        ),
        "temporal_candidate_false_positive_count": (
            len(candidate_keys) - candidate_temporal_hits
        ),
        "task_recall": ratio(len(target_overlap), len(reference_targets)),
        "task_precision": ratio(len(target_overlap), len(candidate_targets)),
    }


def temporal_match_count(
    source: set[tuple[int, int, int]],
    target: set[tuple[int, int, int]],
    *,
    tolerance_s: int,
) -> int:
    target_by_pair: dict[tuple[int, int], list[int]] = {}
    for satellite_id, target_id, start in target:
        target_by_pair.setdefault((satellite_id, target_id), []).append(start)
    for starts in target_by_pair.values():
        starts.sort()

    matched = 0
    for satellite_id, target_id, start in source:
        starts = target_by_pair.get((satellite_id, target_id), [])
        if any(abs(target_start - start) <= tolerance_s for target_start in starts):
            matched += 1
    return matched


def write_candidate_summary_csv(
    path: Path,
    reference: dict[tuple[int, int, int], AreaCandidate],
    coarse: dict[tuple[int, int, int], AreaCandidate],
    refined: dict[tuple[int, int, int], AreaCandidate],
) -> None:
    all_keys = sorted(set(reference) | set(coarse) | set(refined))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "satellite_id",
                "target_id",
                "start",
                "traditional_fraction",
                "eagi_coarse_fraction",
                "eagi_refined_fraction",
            ],
        )
        writer.writeheader()
        for key in all_keys:
            writer.writerow(
                {
                    "satellite_id": key[0],
                    "target_id": key[1],
                    "start": key[2],
                    "traditional_fraction": candidate_fraction(reference, key),
                    "eagi_coarse_fraction": candidate_fraction(coarse, key),
                    "eagi_refined_fraction": candidate_fraction(refined, key),
                },
            )


def candidate_fraction(
    candidates: dict[tuple[int, int, int], AreaCandidate],
    key: tuple[int, int, int],
) -> float | str:
    candidate = candidates.get(key)
    return candidate.coverage_fraction if candidate is not None else ""


def ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def mean(values: Any) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


if __name__ == "__main__":
    main()
