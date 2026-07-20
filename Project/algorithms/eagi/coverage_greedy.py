from __future__ import annotations

import time

from config import SchedulerConfig
from data import (
    Constellation,
    ResourceChecker,
    RuntimeBreakdown,
    Schedule,
    ScheduledObservation,
    SchedulerResult,
    Task,
    TaskSet,
)
from data.eagi import (
    CandidateSource,
    GeometryFullCandidateIndex,
    GridCoverageCandidateIndex,
    GridFulfillment,
)
from data.services import OrbitStateProvider, line_of_sight_vector, transition_time_s


class CandidateGreedyScheduler:
    name = "candidate_greedy"
    candidate_index_type = GridCoverageCandidateIndex
    completed_stat_name = "candidate_completed_tasks"

    def __init__(
        self,
        config: SchedulerConfig,
        candidate_source: CandidateSource | None = None,
        orbit_state_provider: OrbitStateProvider | None = None,
    ) -> None:
        self._config = config
        self._candidate_source = candidate_source
        self._orbit_state_provider = orbit_state_provider

    def run(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> SchedulerResult:
        generation_start = time.perf_counter()
        candidate_index = (
            self._candidate_source
            if self._candidate_source is not None
            else self.candidate_index_type(self._config)
        ).build(
            constellation,
            taskset,
        )
        fulfillment_generation_s = time.perf_counter() - generation_start

        search_start = time.perf_counter()
        schedule: Schedule = {
            satellite.id_: [] for satellite in constellation.sort()
        }
        resource_checker = ResourceChecker.for_inputs(
            constellation,
            taskset,
            self._config,
        )
        completed_tasks: set[int] = set()
        tasks_by_id = {task.id_: task for task in taskset}

        for task in sorted(taskset, key=lambda item: (item.due_time, item.release_time)):
            candidate = self._best_insertable_candidate(
                candidate_index.candidates_for_task(task.id_),
                schedule,
                resource_checker,
                constellation,
                tasks_by_id,
            )
            if candidate is None:
                continue
            schedule[candidate.satellite_id].append(candidate.to_event())
            schedule[candidate.satellite_id] = self._rebuild_transition_times(
                schedule[candidate.satellite_id],
                constellation[candidate.satellite_id],
                tasks_by_id,
            )
            completed_tasks.add(task.id_)

        scheduler_search_s = time.perf_counter() - search_start
        stats = {
            **candidate_index.stats,
            self.completed_stat_name: float(len(completed_tasks)),
        }
        return SchedulerResult(
            schedule=schedule,
            stats=stats,
            runtime=RuntimeBreakdown(
                fulfillment_generation_s=fulfillment_generation_s,
                scheduler_search_s=scheduler_search_s,
            ),
        )

    def _best_insertable_candidate(
        self,
        candidates: list[GridFulfillment],
        schedule: Schedule,
        resource_checker: ResourceChecker,
        constellation: Constellation,
        tasks_by_id: dict[int, Task],
    ) -> GridFulfillment | None:
        for candidate in candidates:
            event = candidate.to_event()
            satellite = constellation[candidate.satellite_id]
            if resource_checker.is_insertable(
                satellite,
                schedule[candidate.satellite_id],
                event,
            ) and self._transition_feasible(
                [*schedule[candidate.satellite_id], event],
                satellite,
                tasks_by_id,
            ):
                return candidate
        return None

    def _transition_feasible(
        self,
        events: list[ScheduledObservation],
        satellite,
        tasks_by_id: dict[int, Task],
    ) -> bool:
        ordered = sorted(events, key=lambda event: (event.start, event.end))
        previous_event: ScheduledObservation | None = None
        previous_los = None
        for event in ordered:
            task = tasks_by_id[event.task_id]
            transition = transition_time_s(
                previous_los,
                satellite,
                task,
                event.start,
                self._config.attitude,
                self._orbit_state_provider,
            )
            if previous_event is None:
                if transition > event.start:
                    return False
            elif transition > event.start - previous_event.end:
                return False
            previous_event = event
            previous_los = line_of_sight_vector(
                satellite,
                task,
                event.start,
                self._orbit_state_provider,
            )
        return True

    def _rebuild_transition_times(
        self,
        events: list[ScheduledObservation],
        satellite,
        tasks_by_id: dict[int, Task],
    ) -> list[ScheduledObservation]:
        rebuilt: list[ScheduledObservation] = []
        previous_los = None
        for event in sorted(events, key=lambda item: (item.start, item.end)):
            task = tasks_by_id[event.task_id]
            transition = transition_time_s(
                previous_los,
                satellite,
                task,
                event.start,
                self._config.attitude,
                self._orbit_state_provider,
            )
            rebuilt.append(
                ScheduledObservation(
                    satellite_id=event.satellite_id,
                    task_id=event.task_id,
                    start=event.start,
                    end=event.end,
                    transition_time=transition,
                    off_nadir_angle_deg=event.off_nadir_angle_deg,
                ),
            )
            previous_los = line_of_sight_vector(
                satellite,
                task,
                event.start,
                self._orbit_state_provider,
            )
        return rebuilt


class EagiCoverageGreedyScheduler(CandidateGreedyScheduler):
    name = "eagi_coverage_greedy"
    candidate_index_type = GridCoverageCandidateIndex
    completed_stat_name = "eagi_completed_tasks"


class GeometryFullGreedyScheduler(CandidateGreedyScheduler):
    name = "geometry_full_greedy"
    candidate_index_type = GeometryFullCandidateIndex
    completed_stat_name = "geometry_completed_tasks"
