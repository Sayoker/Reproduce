from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from config import AlgorithmConfig, AttitudeConfig, EagiConfig, RunConfig, SchedulerConfig
from algorithms.eagi.coverage_greedy import EagiCoverageGreedyScheduler
from data.eagi import GridCoverageCandidateIndex, GridFulfillment, clear_coverage_cache
from data.models import Constellation, TaskSet
from data.models.constants import RADIUS_EARTH
from data.services.geometry import EARTH_ROTATION_RATE_RAD_S, satellite_position_eci
from data.services.orbit_state import OrbitStateSample


class CountingLegacyProvider:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def cache_fingerprint(self) -> str:
        return "counting-legacy-provider-v1"

    def state_at(self, satellite, time_s: float) -> OrbitStateSample:
        self.calls += 1
        inertial = satellite_position_eci(satellite, time_s)
        ecef = self._rotate(inertial, -EARTH_ROTATION_RATE_RAD_S * time_s)
        radius = float(np.linalg.norm(ecef))
        return OrbitStateSample(
            inertial_frame="legacy-eci",
            position_inertial_m=inertial,
            velocity_inertial_mps=np.zeros(3),
            position_ecef_m=ecef,
            subpoint_latitude_deg=math.degrees(
                math.atan2(float(ecef[2]), math.hypot(float(ecef[0]), float(ecef[1])))
            ),
            subpoint_longitude_deg=math.degrees(math.atan2(float(ecef[1]), float(ecef[0]))),
            altitude_m=radius - RADIUS_EARTH,
            source="test",
        )

    def prepare_states(self, requests) -> None:
        return None

    def earth_fixed_to_inertial(self, vector_ecef_m, time_s: float):
        return self._rotate(
            np.asarray(vector_ecef_m, dtype=float),
            EARTH_ROTATION_RATE_RAD_S * time_s,
        )

    def geodetic_to_earth_fixed(
        self,
        latitude_deg: float,
        longitude_deg: float,
        altitude_m: float = 0.0,
    ) -> np.ndarray:
        latitude = math.radians(latitude_deg)
        longitude = math.radians(longitude_deg)
        radius = RADIUS_EARTH + altitude_m
        return np.array(
            [
                radius * math.cos(latitude) * math.cos(longitude),
                radius * math.cos(latitude) * math.sin(longitude),
                radius * math.sin(latitude),
            ]
        )

    @staticmethod
    def _rotate(vector: np.ndarray, theta: float) -> np.ndarray:
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        return np.array(
            [
                cos_t * vector[0] - sin_t * vector[1],
                sin_t * vector[0] + cos_t * vector[1],
                vector[2],
            ]
        )


class OrbitStateProviderTest(unittest.TestCase):
    def test_eagi_candidate_index_uses_injected_provider(self) -> None:
        benchmark = Path("data/benchmark/EAGI")
        constellation = Constellation.load(benchmark / "constellation_10.json")
        taskset = TaskSet.load(benchmark / "taskset_300_realistic.json")
        config = SchedulerConfig(
            run=RunConfig(horizon_s=86_400, scan_step_s=300),
            attitude=AttitudeConfig(max_off_nadir_deg=30.0),
            algorithms=AlgorithmConfig(
                eagi=EagiConfig(
                    backend="simple",
                    resolution_deg=2.0,
                    candidate_refinement_step_s=60,
                    candidate_refinement_window_s=150,
                )
            ),
        )
        provider = CountingLegacyProvider()
        clear_coverage_cache()
        index = GridCoverageCandidateIndex(config, provider).build(constellation, taskset)
        self.assertGreater(provider.calls, 0)
        self.assertEqual(index.stats["eagi_backend"], "simple")

    def test_greedy_scheduler_uses_injected_candidates_and_provider(self) -> None:
        benchmark = Path("data/benchmark/EAGI")
        constellation = Constellation.load(benchmark / "constellation_10.json")
        taskset = TaskSet.load(benchmark / "taskset_300_realistic.json")
        task = taskset[0]

        class OneCandidateSource:
            def __init__(self) -> None:
                self.built = False

            def build(self, _constellation, _taskset):
                self.built = True
                return self

            def candidates_for_task(self, task_id: int):
                if task_id != task.id_:
                    return []
                return [
                    GridFulfillment(
                        satellite_id=0,
                        task_id=task.id_,
                        grid_id="test",
                        start=task.release_time,
                        end=task.release_time + task.duration,
                        transition_time=0.0,
                        off_nadir_angle_deg=0.0,
                    )
                ]

            @property
            def stats(self):
                return {"candidate_source": "unit_test", "candidate_count": 1.0}

        source = OneCandidateSource()
        provider = CountingLegacyProvider()
        scheduler = EagiCoverageGreedyScheduler(
            SchedulerConfig(
                run=RunConfig(horizon_s=86_400, scan_step_s=300),
                attitude=AttitudeConfig(
                    max_off_nadir_deg=30.0,
                    initial_slew_from_nadir=False,
                ),
            ),
            candidate_source=source,
            orbit_state_provider=provider,
        )
        result = scheduler.run(constellation, taskset)

        self.assertTrue(source.built)
        self.assertEqual(result.stats["candidate_source"], "unit_test")
        self.assertEqual(sum(len(events) for events in result.schedule.values()), 1)
        self.assertGreater(provider.calls, 0)


if __name__ == "__main__":
    unittest.main()
