from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from config import SchedulerConfig
from data import (
    Constellation,
    Satellite,
    Schedule,
    ScheduledObservation,
    Task,
    TaskSet,
)
from data.services import (
    is_observable,
    line_of_sight_vector,
    transition_time_s,
)


@dataclass
class SatelliteState:
    available_time: int = 0
    previous_los: np.ndarray | None = None


@dataclass(frozen=True)
class Candidate:
    satellite: Satellite
    task: Task
    start: int
    end: int
    transition_time: float
    off_nadir_angle_deg: float


class GreedyScheduler:
    name = "greedy"

    def __init__(self, config: SchedulerConfig) -> None:
        self._config = config

    def run(self, constellation: Constellation, taskset: TaskSet) -> Schedule:
        schedule: Schedule = {
            satellite.id_: [] for satellite in constellation.sort()
        }
        states = {
            satellite.id_: SatelliteState()
            for satellite in constellation.sort()
        }

        for task in self._ordered_tasks(taskset):
            candidate = self._best_candidate(constellation, states, task)
            if candidate is None:
                continue

            event = ScheduledObservation(
                satellite_id=candidate.satellite.id_,
                task_id=task.id_,
                start=candidate.start,
                end=candidate.end,
                transition_time=candidate.transition_time,
                off_nadir_angle_deg=candidate.off_nadir_angle_deg,
            )
            schedule[candidate.satellite.id_].append(event)
            states[candidate.satellite.id_] = SatelliteState(
                available_time=candidate.end,
                previous_los=line_of_sight_vector(
                    candidate.satellite,
                    task,
                    candidate.start,
                ),
            )

        return schedule

    def _ordered_tasks(self, taskset: TaskSet) -> list[Task]:
        return sorted(
            taskset,
            key=lambda task: (task.due_time, task.release_time),
        )

    def _candidate_score(self, candidate: Candidate) -> tuple[float, ...]:
        return (
            candidate.end,
            candidate.transition_time,
            candidate.off_nadir_angle_deg,
            candidate.satellite.id_,
        )

    def _best_candidate(
        self,
        constellation: Constellation,
        states: dict[int, SatelliteState],
        task: Task,
    ) -> Candidate | None:
        candidates = [
            candidate
            for satellite in constellation.sort()
            if satellite.sensor.type_ == task.sensor_type
            for candidate in [
                self._first_feasible_start(
                    satellite,
                    states[satellite.id_],
                    task,
                ),
            ]
            if candidate is not None
        ]
        if not candidates:
            return None
        return min(candidates, key=self._candidate_score)

    def _first_feasible_start(
        self,
        satellite: Satellite,
        state: SatelliteState,
        task: Task,
    ) -> Candidate | None:
        earliest = max(state.available_time, task.release_time)
        latest = min(task.due_time - task.duration, self._config.horizon_s)
        if earliest > latest:
            return None

        for probe_time in range(
            earliest,
            latest + 1,
            self._config.scan_step_s,
        ):
            transition = transition_time_s(
                state.previous_los,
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

            return Candidate(
                satellite=satellite,
                task=task,
                start=start,
                end=start + task.duration,
                transition_time=transition,
                off_nadir_angle_deg=off_nadir_deg,
            )

        return None
