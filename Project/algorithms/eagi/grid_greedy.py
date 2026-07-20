from __future__ import annotations

import time

from config import SchedulerConfig
from data import (
    Constellation,
    ResourceChecker,
    RuntimeBreakdown,
    Schedule,
    SchedulerResult,
    TaskSet,
)
from data.eagi import GridFulfillment, GridFulfillmentIndex


class EagiGreedyScheduler:
    name = "eagi_greedy"

    def __init__(self, config: SchedulerConfig) -> None:
        self._config = config

    def run(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> SchedulerResult:
        generation_start = time.perf_counter()
        candidate_index = GridFulfillmentIndex(self._config).build(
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

        for task in sorted(taskset, key=lambda item: (item.due_time, item.release_time)):
            candidate = self._best_insertable_candidate(
                candidate_index.candidates_for_task(task.id_),
                schedule,
                resource_checker,
                constellation,
            )
            if candidate is None:
                continue
            schedule[candidate.satellite_id].append(candidate.to_event())
            schedule[candidate.satellite_id].sort(key=lambda event: (event.start, event.end))
            completed_tasks.add(task.id_)

        scheduler_search_s = time.perf_counter() - search_start
        stats = {
            **candidate_index.stats,
            "eagi_completed_tasks": float(len(completed_tasks)),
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
    ) -> GridFulfillment | None:
        for candidate in candidates:
            event = candidate.to_event()
            satellite = constellation[candidate.satellite_id]
            if resource_checker.is_insertable(
                satellite,
                schedule[candidate.satellite_id],
                event,
            ):
                return candidate
        return None
