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

from config import RunConfig
from data.eagi import GeometryFullCandidateIndex, GridCoverageCandidateIndex
from data.models import Constellation, TaskSet
from experiments.run import build_scheduler_config, load_yaml, require_mapping, validate_payload
from experiments.scripts.compare_eagi_candidate_recall import (
    candidate_map,
    pair_keys,
    ratio,
    task_keys,
    temporal_match_count,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a EAGI candidate-generation comparison matrix with reused references.",
    )
    parser.add_argument("configs", nargs="+", help="Experiment YAML configs.")
    parser.add_argument("--output-dir", default="outputs/eagi_recall_analysis")
    parser.add_argument("--reference-scan-step-s", type=int, default=60)
    parser.add_argument("--no-limit-per-pair", action="store_true")
    parser.add_argument("--summary-name", default="candidate_matrix_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    references: dict[tuple[str, str, int, bool], tuple[Any, float, TaskSet]] = {}
    rows: list[dict[str, Any]] = []
    for config_path_text in args.configs:
        config_path = Path(config_path_text)
        payload = load_yaml(config_path)
        validate_payload(payload)
        config = build_scheduler_config(payload)
        if args.no_limit_per_pair:
            config = replace(
                config,
                fulfillments=replace(config.fulfillments, limit_per_pair=False),
            )

        inputs = require_mapping(payload, "inputs")
        constellation_path = str(inputs["constellation"])
        constellation = Constellation.load(ROOT / constellation_path)
        taskset_path = str(inputs["taskset"])
        taskset = TaskSet.load(ROOT / taskset_path)

        reference_key = (
            constellation_path,
            taskset_path,
            args.reference_scan_step_s,
            config.fulfillments.limit_per_pair,
        )
        if reference_key not in references:
            reference_config = replace(
                config,
                run=RunConfig(
                    horizon_s=config.horizon_s,
                    scan_step_s=args.reference_scan_step_s,
                ),
            )
            started = time.perf_counter()
            reference = GeometryFullCandidateIndex(reference_config).build(
                constellation,
                taskset,
            )
            references[reference_key] = (
                reference,
                time.perf_counter() - started,
                taskset,
            )

        reference, reference_s, taskset = references[reference_key]
        started = time.perf_counter()
        eagi = GridCoverageCandidateIndex(config).build(constellation, taskset)
        eagi_s = time.perf_counter() - started

        result = build_result(
            config_name=str(payload["name"]),
            config_path=str(config_path),
            constellation_path=constellation_path,
            num_satellites=len(constellation),
            taskset_path=taskset_path,
            reference=reference,
            eagi=eagi,
            taskset=taskset,
            reference_s=reference_s,
            eagi_s=eagi_s,
            reference_scan_step_s=args.reference_scan_step_s,
            eagi_scan_step_s=config.scan_step_s,
            tolerance_s=config.scan_step_s,
            limit_per_pair=config.fulfillments.limit_per_pair,
            max_per_pair=config.fulfillments.max_per_pair,
        )

        output = output_dir / f"{payload['name']}.json"
        output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        rows.append(summary_row(result))
        print(
            f"{payload['name']}: ref={reference_s:.2f}s eagi={eagi_s:.2f}s "
            f"recall={result['candidate_recall']:.3f} "
            f"task_recall={result['task_recall']:.3f}",
        )

    write_summary(output_dir / args.summary_name, rows)


def build_result(
    *,
    config_name: str,
    config_path: str,
    constellation_path: str,
    num_satellites: int,
    taskset_path: str,
    reference: Any,
    eagi: Any,
    taskset: TaskSet,
    reference_s: float,
    eagi_s: float,
    reference_scan_step_s: int,
    eagi_scan_step_s: int,
    tolerance_s: int,
    limit_per_pair: bool,
    max_per_pair: int,
) -> dict[str, Any]:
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

    return {
        "config_name": config_name,
        "config": config_path,
        "constellation": constellation_path,
        "num_satellites": num_satellites,
        "taskset": taskset_path,
        "limit_per_pair": limit_per_pair,
        "max_per_pair": max_per_pair,
        "reference_scan_step_s": reference_scan_step_s,
        "eagi_scan_step_s": eagi_scan_step_s,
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
        "reference_pair_count": len(reference_pairs),
        "eagi_pair_count": len(eagi_pairs),
        "pair_overlap_count": len(pair_overlap),
        "pair_recall": ratio(len(pair_overlap), len(reference_pairs)),
        "pair_precision": ratio(len(pair_overlap), len(eagi_pairs)),
        "reference_task_count": len(reference_tasks),
        "eagi_task_count": len(eagi_tasks),
        "task_overlap_count": len(task_overlap),
        "task_recall": ratio(len(task_overlap), len(reference_tasks)),
        "task_precision": ratio(len(task_overlap), len(eagi_tasks)),
        "reference_stats": reference.stats,
        "eagi_stats": eagi.stats,
    }


def summary_row(result: dict[str, Any]) -> dict[str, Any]:
    eagi_stats = result["eagi_stats"]
    reference_stats = result["reference_stats"]
    return {
        "config_name": result["config_name"],
        "constellation": result["constellation"],
        "num_satellites": result["num_satellites"],
        "taskset": result["taskset"],
        "backend": eagi_stats.get("eagi_backend", ""),
        "task_neighbor_radius": eagi_stats.get("eagi_task_neighbor_radius", ""),
        "refinement_step_s": eagi_stats.get("eagi_candidate_refinement_step_s", ""),
        "refinement_window_s": eagi_stats.get("eagi_candidate_refinement_window_s", ""),
        "h3_resolution": eagi_stats.get("eagi_h3_resolution", ""),
        "h3_ring_extra": eagi_stats.get("eagi_h3_coverage_ring_extra", ""),
        "reference_generation_s": result["reference_generation_s"],
        "eagi_generation_s": result["eagi_generation_s"],
        "reference_geometry_checks": reference_stats.get("geometry_check_count", ""),
        "eagi_geometry_checks": eagi_stats.get("geometry_check_count", ""),
        "coarse_hits": eagi_stats.get("eagi_coarse_hit_count", ""),
        "reference_candidates": result["reference_candidate_count"],
        "eagi_candidates": result["eagi_candidate_count"],
        "candidate_recall": result["candidate_recall"],
        "candidate_precision": result["candidate_precision"],
        "task_recall": result["task_recall"],
        "task_precision": result["task_precision"],
    }


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
