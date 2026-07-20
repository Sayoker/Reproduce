from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from config import SchedulerConfig

from ..models.constellations import Constellation, Satellite
from ..models.downlinks import DownlinkPlan, DownlinkWindow
from ..models.schedules import ScheduledObservation
from ..models.tasksets import TaskSet

def is_time_insertable(
    events: list[ScheduledObservation],
    candidate: ScheduledObservation,
) -> bool:
    return all(
        candidate.end <= event.start or event.end <= candidate.start
        for event in events
        if event.task_id != candidate.task_id
    )


class ResourceChecker:
    def __init__(
        self,
        taskset: TaskSet,
        downlink_plan: DownlinkPlan | None,
        *,
        memory_capacity_per_satellite: float | None = None,
    ) -> None:
        self._tasks_by_id = {task.id_: task for task in taskset}
        self._downlink_plan = downlink_plan
        self._memory_capacity_per_satellite = memory_capacity_per_satellite
        self._windows_by_satellite: dict[int, list[DownlinkWindow]] = {}
        if downlink_plan is not None:
            satellite_ids = {
                window.satellite_id
                for window in downlink_plan.downlink_windows
            }
            self._windows_by_satellite = {
                satellite_id: downlink_plan.windows_for_satellite(satellite_id)
                for satellite_id in satellite_ids
            }

    @classmethod
    def for_inputs(
        cls,
        constellation: Constellation,
        taskset: TaskSet,
        config: SchedulerConfig,
    ) -> "ResourceChecker":
        has_memory_model = any(
            satellite.memory_capacity > 0
            for satellite in constellation.values()
        ) and any(task.memory_required > 0 for task in taskset)
        if not has_memory_model or config.resources.downlink_path is None:
            return cls(
                taskset,
                None,
                memory_capacity_per_satellite=(
                    config.resources.memory_capacity_per_satellite
                ),
            )

        downlink_path = Path(config.resources.downlink_path)
        if not downlink_path.exists():
            raise FileNotFoundError(f"downlink plan not found: {downlink_path}")
        return cls(
            taskset,
            DownlinkPlan.load(downlink_path),
            memory_capacity_per_satellite=config.resources.memory_capacity_per_satellite,
        )

    def is_insertable(
        self,
        satellite: Satellite,
        events: list[ScheduledObservation],
        candidate: ScheduledObservation,
    ) -> bool:
        if not is_time_insertable(events, candidate):
            return False
        if not self._storage_capacity_feasible(satellite, [*events, candidate]):
            return False
        if self._downlink_plan is None:
            return True
        if self._overlaps_downlink(satellite.id_, candidate):
            return False
        return self._memory_downlink_feasible(satellite, [*events, candidate])

    def _memory_capacity(self, satellite: Satellite) -> float:
        if self._memory_capacity_per_satellite is not None:
            return self._memory_capacity_per_satellite
        return satellite.memory_capacity

    def _storage_capacity_feasible(
        self,
        satellite: Satellite,
        events: list[ScheduledObservation],
    ) -> bool:
        capacity = self._memory_capacity(satellite)
        if capacity <= 0:
            return True
        memory_used = sum(
            self._tasks_by_id[event.task_id].memory_required
            for event in events
        )
        return memory_used <= capacity

    def _overlaps_downlink(
        self,
        satellite_id: int,
        event: ScheduledObservation,
    ) -> bool:
        return any(
            not (event.end <= window.start or window.end <= event.start)
            for window in self._windows_by_satellite.get(satellite_id, [])
        )

    def _memory_downlink_feasible(
        self,
        satellite: Satellite,
        events: list[ScheduledObservation],
    ) -> bool:
        windows = self._windows_by_satellite.get(satellite.id_, [])
        if not windows:
            return False

        memory_by_window: dict[int, float] = defaultdict(float)
        for event in sorted(events, key=lambda item: (item.end, item.start)):
            task = self._tasks_by_id[event.task_id]
            if task.memory_required <= 0:
                continue
            next_window = self._first_future_window(windows, event.end)
            if next_window is None:
                return False
            memory_by_window[next_window.id_] += task.memory_required
            satellite_capacity = self._memory_capacity(satellite)
            limit = (
                next_window.capacity
                if satellite_capacity <= 0
                else min(satellite_capacity, next_window.capacity)
            )
            if memory_by_window[next_window.id_] > limit:
                return False
        return True

    @staticmethod
    def _first_future_window(
        windows: list[DownlinkWindow],
        time_s: int,
    ) -> DownlinkWindow | None:
        for window in windows:
            if window.start >= time_s:
                return window
        return None
