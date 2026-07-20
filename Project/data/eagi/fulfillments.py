from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from config import SchedulerConfig
from data.models import Constellation
from data.services import FulfillmentIndex
from data.models import ScheduledObservation
from data.models import TaskSet

from .grid import GridId
from .resource_mapping import map_fulfillment_to_resource_mode
from .simple_grid import SimpleGridSystem
from .task_mapping import GridTaskDemand, map_tasks_to_grid, task_grid_stats


@dataclass(frozen=True)
class GridFulfillment:
    satellite_id: int
    task_id: int
    grid_id: GridId
    start: int
    end: int
    transition_time: float
    off_nadir_angle_deg: float
    reward: float = 1.0
    resource_cost: float = 0.0
    success_probability: float = 1.0
    coarse_time_s: int | None = None

    def to_event(self) -> ScheduledObservation:
        return ScheduledObservation(
            satellite_id=self.satellite_id,
            task_id=self.task_id,
            start=self.start,
            end=self.end,
            transition_time=self.transition_time,
            off_nadir_angle_deg=self.off_nadir_angle_deg,
        )


class GridFulfillmentIndex:
    def __init__(self, config: SchedulerConfig) -> None:
        self._config = config
        self._grid = SimpleGridSystem(config.eagi.resolution_deg)
        self._demands: dict[int, GridTaskDemand] = {}
        self._by_task: dict[int, list[GridFulfillment]] = defaultdict(list)
        self._by_satellite: dict[int, list[GridFulfillment]] = defaultdict(list)
        self._grid_counts: Counter[GridId] = Counter()
        self._base_stats: dict[str, float] = {}

    def build(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> "GridFulfillmentIndex":
        if self._config.eagi.backend != "simple":
            raise ValueError(f"unsupported EAGI backend: {self._config.eagi.backend}")

        self._demands = map_tasks_to_grid(taskset, self._grid)
        base_index = FulfillmentIndex(self._config).build(constellation, taskset)
        self._base_stats = base_index.stats

        for satellite in constellation.sort():
            for task in taskset:
                demand = self._demands[task.id_]
                for fulfillment in base_index.candidates(satellite.id_, task.id_):
                    mode = map_fulfillment_to_resource_mode(
                        fulfillment,
                        demand.grid_id,
                    )
                    candidate = GridFulfillment(
                        satellite_id=mode.satellite_id,
                        task_id=task.id_,
                        grid_id=mode.grid_id,
                        start=mode.start,
                        end=mode.end,
                        transition_time=mode.transition_time,
                        off_nadir_angle_deg=mode.off_nadir_angle_deg,
                        resource_cost=mode.memory_cost,
                        success_probability=mode.success_probability,
                    )
                    self._by_task[task.id_].append(candidate)
                    self._by_satellite[satellite.id_].append(candidate)
                    self._grid_counts[demand.grid_id] += 1

        for candidates in self._by_task.values():
            candidates.sort(key=self._candidate_sort_key)
        for candidates in self._by_satellite.values():
            candidates.sort(key=self._candidate_sort_key)
        return self

    def candidates_for_task(self, task_id: int) -> list[GridFulfillment]:
        return self._by_task.get(task_id, [])

    @property
    def stats(self) -> dict[str, float | str]:
        hotspot_grid_id, hotspot_count = (
            self._grid_counts.most_common(1)[0] if self._grid_counts else ("", 0)
        )
        pair_count = sum(1 for candidates in self._by_task.values() if candidates)
        candidate_count = sum(len(candidates) for candidates in self._by_task.values())
        return {
            "eagi_backend": self._config.eagi.backend,
            "eagi_resolution_deg": self._config.eagi.resolution_deg,
            **task_grid_stats(self._demands),
            "eagi_candidate_task_count": float(pair_count),
            "eagi_candidate_count": float(candidate_count),
            "eagi_candidate_grid_count": float(len(self._grid_counts)),
            "eagi_avg_candidates_per_candidate_task": (
                candidate_count / pair_count if pair_count else 0.0
            ),
            "eagi_hotspot_candidate_grid_id": hotspot_grid_id,
            "eagi_hotspot_candidate_count": float(hotspot_count),
            **{
                f"base_{key}": value
                for key, value in self._base_stats.items()
            },
        }

    @staticmethod
    def _candidate_sort_key(candidate: GridFulfillment) -> tuple[float, ...]:
        return (
            candidate.end,
            candidate.start,
            candidate.off_nadir_angle_deg,
            candidate.satellite_id,
        )
