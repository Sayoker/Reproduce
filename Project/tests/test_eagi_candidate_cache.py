from __future__ import annotations

import unittest
from pathlib import Path

from config import (
    AlgorithmConfig,
    AttitudeConfig,
    EagiConfig,
    FulfillmentConfig,
    ResourceConfig,
    RunConfig,
    SchedulerConfig,
)
from algorithms.eagi import EagiCoverageAlnsScheduler
from data.eagi import GridCoverageCandidateIndex, clear_coverage_cache
from data.models import Constellation, TaskSet


class EagiCandidateCacheTest(unittest.TestCase):
    def test_coverage_cache_reuses_constellation_scan(self) -> None:
        config = SchedulerConfig(
            run=RunConfig(horizon_s=86400, scan_step_s=300),
            attitude=AttitudeConfig(max_off_nadir_deg=30.0),
            algorithms=AlgorithmConfig(eagi=EagiConfig(resolution_deg=2.0)),
        )
        benchmark = Path("data/benchmark/EAGI")
        constellation = Constellation.load(benchmark / "constellation_10.json")
        taskset = TaskSet.load(benchmark / "taskset_300_realistic.json")

        clear_coverage_cache()
        first = GridCoverageCandidateIndex(config).build(constellation, taskset)
        second = GridCoverageCandidateIndex(config).build(constellation, taskset)

        self.assertEqual(first.stats["eagi_coverage_cache_hit"], 0.0)
        self.assertEqual(second.stats["eagi_coverage_cache_hit"], 1.0)
        self.assertEqual(first.stats["candidate_count"], second.stats["candidate_count"])

    def test_coverage_candidates_respect_pair_limit_toggle(self) -> None:
        benchmark = Path("data/benchmark/EAGI")
        constellation = Constellation.load(benchmark / "constellation_10.json")
        taskset = TaskSet.load(benchmark / "taskset_300_realistic.json")
        base = {
            "run": RunConfig(horizon_s=86400, scan_step_s=300),
            "attitude": AttitudeConfig(max_off_nadir_deg=30.0),
            "algorithms": AlgorithmConfig(eagi=EagiConfig(resolution_deg=2.0)),
        }
        limited = SchedulerConfig(
            **base,
            fulfillments=FulfillmentConfig(max_per_pair=1, limit_per_pair=True),
        )
        unlimited = SchedulerConfig(
            **base,
            fulfillments=FulfillmentConfig(max_per_pair=1, limit_per_pair=False),
        )

        clear_coverage_cache()
        limited_index = GridCoverageCandidateIndex(limited).build(constellation, taskset)
        unlimited_index = GridCoverageCandidateIndex(unlimited).build(
            constellation,
            taskset,
        )

        self.assertLessEqual(
            limited_index.stats["candidate_count"],
            unlimited_index.stats["candidate_count"],
        )
        self.assertEqual(limited_index.stats["candidate_limit_per_pair"], 1.0)
        self.assertEqual(unlimited_index.stats["candidate_limit_per_pair"], 0.0)

    def test_refinement_and_neighbor_expansion_add_candidates(self) -> None:
        benchmark = Path("data/benchmark/EAGI")
        constellation = Constellation.load(benchmark / "constellation_10.json")
        taskset = TaskSet.load(benchmark / "taskset_300_realistic.json")
        base = {
            "run": RunConfig(horizon_s=86400, scan_step_s=300),
            "attitude": AttitudeConfig(max_off_nadir_deg=30.0),
            "fulfillments": FulfillmentConfig(limit_per_pair=False),
        }
        default = SchedulerConfig(
            **base,
            algorithms=AlgorithmConfig(eagi=EagiConfig(resolution_deg=2.0)),
        )
        expanded = SchedulerConfig(
            **base,
            algorithms=AlgorithmConfig(
                eagi=EagiConfig(
                    resolution_deg=2.0,
                    task_neighbor_radius=1,
                    candidate_refinement_step_s=60,
                ),
            ),
        )

        clear_coverage_cache()
        default_index = GridCoverageCandidateIndex(default).build(
            constellation,
            taskset,
        )
        expanded_index = GridCoverageCandidateIndex(expanded).build(
            constellation,
            taskset,
        )

        self.assertGreaterEqual(
            expanded_index.stats["candidate_count"],
            default_index.stats["candidate_count"],
        )
        self.assertEqual(expanded_index.stats["eagi_task_neighbor_radius"], 1.0)
        self.assertEqual(expanded_index.stats["eagi_candidate_refinement_step_s"], 60.0)
        self.assertEqual(expanded_index.stats["eagi_candidate_refinement_window_s"], 150.0)

    def test_h3_backend_builds_coverage_candidates(self) -> None:
        benchmark = Path("data/benchmark/EAGI")
        constellation = Constellation.load(benchmark / "constellation_10.json")
        taskset = TaskSet.load(benchmark / "taskset_300_realistic.json")
        config = SchedulerConfig(
            run=RunConfig(horizon_s=86400, scan_step_s=300),
            attitude=AttitudeConfig(max_off_nadir_deg=30.0),
            fulfillments=FulfillmentConfig(limit_per_pair=False),
            algorithms=AlgorithmConfig(
                eagi=EagiConfig(
                    backend="h3",
                    h3_resolution=2,
                    h3_coverage_ring_extra=0,
                    candidate_refinement_step_s=60,
                    candidate_refinement_window_s=150,
                ),
            ),
        )

        clear_coverage_cache()
        index = GridCoverageCandidateIndex(config).build(constellation, taskset)

        self.assertEqual(index.stats["eagi_backend"], "h3")
        self.assertEqual(index.stats["eagi_h3_resolution"], 2.0)
        self.assertEqual(index.stats["eagi_h3_coverage_ring_extra"], 0.0)
        self.assertGreater(index.stats["candidate_count"], 0.0)

    def test_eagi_alns_respects_memory_capacity_override(self) -> None:
        benchmark = Path("data/benchmark/EAGI")
        constellation = Constellation.load(benchmark / "constellation_10.json")
        taskset = TaskSet.load(benchmark / "taskset_300_realistic.json")
        capacity = 120.0
        config = SchedulerConfig(
            run=RunConfig(horizon_s=86400, scan_step_s=300),
            attitude=AttitudeConfig(max_off_nadir_deg=30.0),
            resources=ResourceConfig(memory_capacity_per_satellite=capacity),
            fulfillments=FulfillmentConfig(max_per_pair=1, limit_per_pair=True),
            algorithms=AlgorithmConfig(
                eagi=EagiConfig(
                    resolution_deg=2.0,
                    candidate_refinement_step_s=60,
                    candidate_refinement_window_s=150,
                ),
            ),
        )

        result = EagiCoverageAlnsScheduler(config).run(constellation, taskset)
        tasks = {task.id_: task for task in taskset}
        for events in result.schedule.values():
            used = sum(tasks[event.task_id].memory_required for event in events)
            self.assertLessEqual(used, capacity + 1e-9)
        self.assertEqual(result.stats["alns_memory_violation_count"], 0.0)
        self.assertEqual(result.stats["alns_memory_capacity_per_satellite"], capacity)


if __name__ == "__main__":
    unittest.main()
