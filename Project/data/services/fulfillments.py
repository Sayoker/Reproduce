from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import SchedulerConfig

from ..models.constellations import Constellation, Satellite
from .geometry import is_observable, transition_time_s
from ..models.schedules import ScheduledObservation
from ..models.tasksets import Task, TaskSet


@dataclass(frozen=True)
class Fulfillment:
    satellite: Satellite
    task: Task
    start: int
    end: int
    transition_time: float
    off_nadir_angle_deg: float

    def to_event(self) -> ScheduledObservation:
        return ScheduledObservation(
            satellite_id=self.satellite.id_,
            task_id=self.task.id_,
            start=self.start,
            end=self.end,
            transition_time=self.transition_time,
            off_nadir_angle_deg=self.off_nadir_angle_deg,
        )


class FulfillmentIndex:
    def __init__(self, config: SchedulerConfig) -> None:
        self._config = config
        self._max_per_pair = max(1, config.fulfillments.max_per_pair)
        self._limit_per_pair = config.fulfillments.limit_per_pair
        self._by_sat_task: dict[tuple[int, int], list[Fulfillment]] = {}
        self._by_task_orbit: dict[tuple[int, int], set[int]] = defaultdict(set)
        self._candidate_count = 0

    def build(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> "FulfillmentIndex":
        for satellite in constellation.sort():
            for task in taskset:
                if satellite.sensor.type_ != task.sensor_type:
                    continue
                fulfillments = self._feasible_fulfillments(satellite, task)
                if not fulfillments:
                    continue
                self._by_sat_task[(satellite.id_, task.id_)] = fulfillments
                self._by_task_orbit[(task.id_, satellite.orbit_id)].add(
                    satellite.id_,
                )
                self._candidate_count += len(fulfillments)
        return self

    def get(self, satellite_id: int, task_id: int) -> Fulfillment | None:
        candidates = self.candidates(satellite_id, task_id)
        return candidates[0] if candidates else None

    def candidates(self, satellite_id: int, task_id: int) -> list[Fulfillment]:
        return self._by_sat_task.get((satellite_id, task_id), [])

    def dump(
        self,
        path: str | Path,
        *,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> None:
        payload = {
            "metadata": {
                "horizon_s": self._config.horizon_s,
                "scan_step_s": self._config.scan_step_s,
                "max_per_pair": self._max_per_pair,
                "limit_per_pair": self._limit_per_pair,
                "num_satellites": len(constellation),
                "num_tasks": len(taskset),
                "candidate_count": self._candidate_count,
                "pair_count": len(self._by_sat_task),
            },
            "records": self.to_records(),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def to_records(self) -> list[dict[str, int | float]]:
        records: list[dict[str, int | float]] = []
        for (satellite_id, task_id), candidates in sorted(self._by_sat_task.items()):
            for candidate in candidates:
                records.append(
                    {
                        "satellite_id": satellite_id,
                        "task_id": task_id,
                        "start": candidate.start,
                        "end": candidate.end,
                        "transition_time": candidate.transition_time,
                        "off_nadir_angle_deg": candidate.off_nadir_angle_deg,
                    }
                )
        return records

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        config: SchedulerConfig,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> "FulfillmentIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"invalid fulfillment cache: {path}")
        records = payload.get("records")
        metadata = payload.get("metadata", {})
        if not isinstance(records, list) or not isinstance(metadata, dict):
            raise ValueError(f"invalid fulfillment cache structure: {path}")
        expected = {
            "horizon_s": config.horizon_s,
            "scan_step_s": config.scan_step_s,
            "max_per_pair": max(1, config.fulfillments.max_per_pair),
            "num_satellites": len(constellation),
            "num_tasks": len(taskset),
        }
        if "limit_per_pair" in metadata:
            expected["limit_per_pair"] = config.fulfillments.limit_per_pair
        elif not config.fulfillments.limit_per_pair:
            raise ValueError(
                f"fulfillment cache metadata mismatch (limit_per_pair): {path}"
            )
        mismatches = [
            key
            for key, value in expected.items()
            if metadata.get(key) != value
        ]
        if mismatches:
            keys = ", ".join(mismatches)
            raise ValueError(f"fulfillment cache metadata mismatch ({keys}): {path}")

        satellites = dict(constellation.items())
        tasks = {task.id_: task for task in taskset}
        index = cls(config)
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"invalid fulfillment record in cache: {path}")
            satellite_id = int(record["satellite_id"])
            task_id = int(record["task_id"])
            satellite = satellites[satellite_id]
            task = tasks[task_id]
            fulfillment = Fulfillment(
                satellite=satellite,
                task=task,
                start=int(record["start"]),
                end=int(record["end"]),
                transition_time=float(record["transition_time"]),
                off_nadir_angle_deg=float(record["off_nadir_angle_deg"]),
            )
            key = (satellite_id, task_id)
            index._by_sat_task.setdefault(key, []).append(fulfillment)
            index._by_task_orbit[(task_id, satellite.orbit_id)].add(satellite_id)
            index._candidate_count += 1
        return index

    @property
    def stats(self) -> dict[str, float]:
        pair_count = len(self._by_sat_task)
        return {
            "fulfillment_pair_count": float(pair_count),
            "fulfillment_candidate_count": float(self._candidate_count),
            "avg_fulfillments_per_pair": (
                self._candidate_count / pair_count if pair_count else 0.0
            ),
            "max_fulfillments_per_pair": float(self._max_per_pair),
            "fulfillment_limit_per_pair": float(self._limit_per_pair),
        }

    def orbit_supply(self, task: Task, orbit_id: int) -> int:
        return len(self._by_task_orbit.get((task.id_, orbit_id), set()))

    def max_orbit_supply(self, task: Task, orbit_ids: list[int]) -> int:
        return max(
            (self.orbit_supply(task, orbit_id) for orbit_id in orbit_ids),
            default=0,
        )

    def _feasible_fulfillments(
        self,
        satellite: Satellite,
        task: Task,
    ) -> list[Fulfillment]:
        latest = min(task.due_time - task.duration, self._config.horizon_s)
        if task.release_time > latest:
            return []

        fulfillments: list[Fulfillment] = []
        seen_starts: set[int] = set()
        for probe_time in range(
            task.release_time,
            latest + 1,
            self._config.scan_step_s,
        ):
            transition = transition_time_s(
                None,
                satellite,
                task,
                probe_time,
                self._config.attitude,
            )
            start = int(math.ceil(probe_time + transition))
            if start > latest:
                continue

            observable, off_nadir_deg = is_observable(
                satellite,
                task,
                start,
                self._config.attitude,
            )
            if not observable:
                continue

            if start in seen_starts:
                continue
            seen_starts.add(start)
            fulfillments.append(
                Fulfillment(
                    satellite=satellite,
                    task=task,
                    start=start,
                    end=start + task.duration,
                    transition_time=transition,
                    off_nadir_angle_deg=off_nadir_deg,
                )
            )
            if self._limit_per_pair and len(fulfillments) >= self._max_per_pair:
                break

        return fulfillments
