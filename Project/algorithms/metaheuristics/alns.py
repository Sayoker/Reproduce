from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

from config import SchedulerConfig
from data import (
    Constellation,
    RuntimeBreakdown,
    Satellite,
    Schedule,
    ScheduledObservation,
    SchedulerResult,
    Task,
    TaskSet,
)
from data.services import is_observable, line_of_sight_vector, transition_time_s


@dataclass(frozen=True)
class AlnsCandidate:
    satellite: Satellite
    task: Task
    start: int
    end: int
    off_nadir_angle_deg: float
    grid_id: str | None = None

    @property
    def satellite_id(self) -> int:
        return self.satellite.id_

    @property
    def task_id(self) -> int:
        return self.task.id_


Solution = dict[int, list[AlnsCandidate]]
RemovalOperator = Callable[[Solution, int], tuple[Solution, set[int]]]
InsertionOperator = Callable[[Solution, set[int]], Solution]


class AlnsScheduler:
    name = "alns"

    _SIGMA_GLOBAL = 30.0
    _SIGMA_IMPROVED = 20.0
    _SIGMA_ACCEPTED_WORSE = 10.0
    _SIGMA_REJECTED = 1.0

    def __init__(self, config: SchedulerConfig) -> None:
        self._config = config
        self._settings = config.alns
        self._rng = random.Random(self._settings.seed)
        self._tasks_by_id: dict[int, Task] = {}
        self._satellites_by_id: dict[int, Satellite] = {}
        self._candidates_by_task: dict[int, list[AlnsCandidate]] = {}
        self._candidate_counts: dict[int, int] = {}
        self._candidate_source_stats: dict[str, float | str] = {}

    def run(self, constellation: Constellation, taskset: TaskSet) -> SchedulerResult:
        started = time.perf_counter()
        self._tasks_by_id = {task.id_: task for task in taskset}
        self._satellites_by_id = dict(constellation.items())

        candidate_started = time.perf_counter()
        self._candidates_by_task = self._build_candidates(constellation, taskset)
        self._candidate_counts = {
            task.id_: len(self._candidates_by_task.get(task.id_, []))
            for task in taskset
        }
        candidate_s = time.perf_counter() - candidate_started

        search_started = time.perf_counter()
        current = self._initial_solution(taskset)
        best = self._clone_solution(current)
        current_value = self._objective(current)
        best_value = current_value
        best_iteration = 0

        removal_operators = self._removal_operators()
        insertion_operators = self._insertion_operators()
        removal_weights = {name: 1.0 for name in removal_operators}
        insertion_weights = {name: 1.0 for name in insertion_operators}
        removal_scores = {name: 0.0 for name in removal_operators}
        insertion_scores = {name: 0.0 for name in insertion_operators}
        removal_uses = {name: 0 for name in removal_operators}
        insertion_uses = {name: 0 for name in insertion_operators}

        temperature = max(1.0, -0.05 * max(1.0, current_value) / math.log(0.5))
        iterations = self._settings.iterations
        removal_size = self._removal_size(current)

        for iteration in range(1, iterations + 1):
            removal_name = self._select_operator(removal_weights)
            insertion_name = self._select_operator(insertion_weights)
            removal_uses[removal_name] += 1
            insertion_uses[insertion_name] += 1

            destroyed, removed_task_ids = removal_operators[removal_name](
                current,
                removal_size,
            )
            candidate_task_ids = self._unscheduled_task_ids(destroyed) | removed_task_ids
            repaired = insertion_operators[insertion_name](destroyed, candidate_task_ids)
            repaired_value = self._objective(repaired)

            accepted = False
            score_delta = self._SIGMA_REJECTED
            if repaired_value > best_value:
                current = repaired
                current_value = repaired_value
                best = self._clone_solution(repaired)
                best_value = repaired_value
                best_iteration = iteration
                accepted = True
                score_delta = self._SIGMA_GLOBAL
            elif repaired_value > current_value:
                current = repaired
                current_value = repaired_value
                accepted = True
                score_delta = self._SIGMA_IMPROVED
            else:
                probability = math.exp(
                    min(0.0, (repaired_value - current_value) / max(temperature, 1e-9)),
                )
                if self._rng.random() < probability:
                    current = repaired
                    current_value = repaired_value
                    accepted = True
                    score_delta = self._SIGMA_ACCEPTED_WORSE

            removal_scores[removal_name] += score_delta
            insertion_scores[insertion_name] += score_delta
            temperature *= self._settings.annealing_coefficient

            if iteration % self._settings.segment_size == 0:
                self._update_weights(removal_weights, removal_scores)
                self._update_weights(insertion_weights, insertion_scores)
                removal_scores = {name: 0.0 for name in removal_operators}
                insertion_scores = {name: 0.0 for name in insertion_operators}

            if accepted:
                removal_size = self._removal_size(current)

        search_s = time.perf_counter() - search_started
        schedule = self._to_schedule(best)
        total_s = time.perf_counter() - started
        completed = self._scheduled_task_ids(best)
        feasible_task_count = sum(1 for task in taskset if self._candidate_counts[task.id_] > 0)
        memory_stats = self._memory_stats(best)
        stats = {
            "alns_iterations": float(iterations),
            "alns_best_iteration": float(best_iteration),
            "alns_objective": float(best_value),
            "alns_completed_tasks": float(len(completed)),
            "alns_feasible_task_count": float(feasible_task_count),
            "alns_candidate_count": float(sum(self._candidate_counts.values())),
            "alns_avg_candidates_per_feasible_task": (
                sum(self._candidate_counts.values()) / feasible_task_count
                if feasible_task_count
                else 0.0
            ),
            **memory_stats,
            **self._candidate_source_stats,
            **{f"alns_removal_weight_{name}": weight for name, weight in removal_weights.items()},
            **{f"alns_insertion_weight_{name}": weight for name, weight in insertion_weights.items()},
            **{f"alns_removal_uses_{name}": float(count) for name, count in removal_uses.items()},
            **{f"alns_insertion_uses_{name}": float(count) for name, count in insertion_uses.items()},
        }
        return SchedulerResult(
            schedule=schedule,
            stats=stats,
            runtime=RuntimeBreakdown(
                total_s=total_s,
                fulfillment_generation_s=candidate_s,
                scheduler_search_s=search_s,
            ),
        )

    def _build_candidates(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> dict[int, list[AlnsCandidate]]:
        by_task: dict[int, list[AlnsCandidate]] = defaultdict(list)
        for satellite in constellation.sort():
            for task in taskset:
                if satellite.sensor.type_ != task.sensor_type:
                    continue
                latest = min(task.due_time - task.duration, self._config.horizon_s)
                if task.release_time > latest:
                    continue
                for start in range(task.release_time, latest + 1, self._config.scan_step_s):
                    observable, off_nadir_deg = is_observable(
                        satellite,
                        task,
                        start,
                        self._config.attitude,
                    )
                    if not observable:
                        continue
                    by_task[task.id_].append(
                        AlnsCandidate(
                            satellite=satellite,
                            task=task,
                            start=start,
                            end=start + task.duration,
                            off_nadir_angle_deg=off_nadir_deg,
                        ),
                    )
        for candidates in by_task.values():
            candidates.sort(
                key=lambda candidate: (
                    candidate.start,
                    candidate.end,
                    candidate.off_nadir_angle_deg,
                    candidate.satellite_id,
                ),
            )
        return dict(by_task)

    def _removal_operators(self) -> dict[str, RemovalOperator]:
        return {
            "random_removal": self._random_removal,
            "priority_removal": self._priority_removal,
            "opportunity_removal": self._opportunity_removal,
            "conflict_removal": self._conflict_removal,
            "cluster_count_removal": self._cluster_count_removal,
            "cluster_profit_removal": self._cluster_profit_removal,
        }

    def _insertion_operators(self) -> dict[str, InsertionOperator]:
        return {
            "greedy_insertion": self._greedy_insertion,
            "minimum_opportunity_insertion": self._minimum_opportunity_insertion,
            "minimum_conflict_insertion": self._minimum_conflict_insertion,
        }

    def _initial_solution(self, taskset: TaskSet) -> Solution:
        solution: Solution = {}
        ordered_tasks = sorted(
            taskset,
            key=lambda task: (-self._reward(task.id_), task.release_time, task.due_time),
        )
        for task in ordered_tasks:
            insertion = self._best_insertion(
                solution,
                task.id_,
                key=lambda candidate: (
                    abs(candidate.start - ((task.release_time + task.due_time) / 2.0)),
                    candidate.off_nadir_angle_deg,
                    candidate.start,
                ),
            )
            if insertion is not None:
                self._insert_candidate(solution, insertion)
        return solution

    def _greedy_insertion(self, solution: Solution, task_ids: set[int]) -> Solution:
        repaired = self._clone_solution(solution)
        for task_id in sorted(task_ids, key=lambda item: (-self._reward(item), item)):
            insertion = self._best_insertion(
                repaired,
                task_id,
                key=lambda candidate: (
                    -self._reward(candidate.task_id),
                    candidate.start,
                    candidate.off_nadir_angle_deg,
                ),
            )
            if insertion is not None:
                self._insert_candidate(repaired, insertion)
        return repaired

    def _minimum_opportunity_insertion(self, solution: Solution, task_ids: set[int]) -> Solution:
        repaired = self._clone_solution(solution)
        for task_id in sorted(task_ids, key=lambda item: (self._candidate_counts.get(item, 0), item)):
            insertion = self._best_insertion(
                repaired,
                task_id,
                key=lambda candidate: (candidate.start, candidate.off_nadir_angle_deg),
            )
            if insertion is not None:
                self._insert_candidate(repaired, insertion)
        return repaired

    def _minimum_conflict_insertion(self, solution: Solution, task_ids: set[int]) -> Solution:
        repaired = self._clone_solution(solution)
        for task_id in sorted(task_ids, key=lambda item: (self._task_conflict_score(repaired, item), item)):
            insertion = self._best_insertion(
                repaired,
                task_id,
                key=lambda candidate: (
                    self._candidate_conflict_count(repaired, candidate),
                    candidate.off_nadir_angle_deg,
                    candidate.start,
                ),
            )
            if insertion is not None:
                self._insert_candidate(repaired, insertion)
        return repaired

    def _random_removal(self, solution: Solution, count: int) -> tuple[Solution, set[int]]:
        candidates = self._scheduled_candidates(solution)
        self._rng.shuffle(candidates)
        return self._remove_candidates(solution, candidates[:count])

    def _priority_removal(self, solution: Solution, count: int) -> tuple[Solution, set[int]]:
        candidates = sorted(
            self._scheduled_candidates(solution),
            key=lambda candidate: (self._reward(candidate.task_id), -candidate.end),
        )
        return self._remove_candidates(solution, candidates[:count])

    def _opportunity_removal(self, solution: Solution, count: int) -> tuple[Solution, set[int]]:
        candidates = sorted(
            self._scheduled_candidates(solution),
            key=lambda candidate: (
                -self._candidate_counts.get(candidate.task_id, 0),
                self._reward(candidate.task_id),
            ),
        )
        return self._remove_candidates(solution, candidates[:count])

    def _conflict_removal(self, solution: Solution, count: int) -> tuple[Solution, set[int]]:
        candidates = sorted(
            self._scheduled_candidates(solution),
            key=lambda candidate: self._candidate_conflict_count(solution, candidate),
            reverse=True,
        )
        return self._remove_candidates(solution, candidates[:count])

    def _cluster_count_removal(self, solution: Solution, count: int) -> tuple[Solution, set[int]]:
        by_orbit = self._candidates_by_orbit(solution)
        ordered = sorted(by_orbit.values(), key=lambda items: (len(items), sum(self._reward(c.task_id) for c in items)))
        return self._remove_from_clusters(solution, ordered, count)

    def _cluster_profit_removal(self, solution: Solution, count: int) -> tuple[Solution, set[int]]:
        by_orbit = self._candidates_by_orbit(solution)
        ordered = sorted(by_orbit.values(), key=lambda items: (sum(self._reward(c.task_id) for c in items), len(items)))
        return self._remove_from_clusters(solution, ordered, count)

    def _best_insertion(
        self,
        solution: Solution,
        task_id: int,
        *,
        key: Callable[[AlnsCandidate], tuple[float, ...]],
    ) -> AlnsCandidate | None:
        if task_id in self._scheduled_task_ids(solution):
            return None
        candidates = [
            candidate
            for candidate in self._candidates_by_task.get(task_id, [])
            if self._is_insertable(solution, candidate)
        ]
        if not candidates:
            return None
        return min(candidates, key=key)

    def _is_insertable(self, solution: Solution, candidate: AlnsCandidate) -> bool:
        if candidate.end > self._config.horizon_s:
            return False
        if candidate.task_id in self._scheduled_task_ids(solution):
            return False
        events = [*solution.get(candidate.satellite_id, []), candidate]
        events.sort(key=lambda item: (item.start, item.end, item.task_id))
        return self._sequence_feasible(events)

    def _sequence_feasible(self, events: list[AlnsCandidate]) -> bool:
        if not events:
            return True
        memory_used = 0.0
        satellite = events[0].satellite
        previous_los: np.ndarray | None = None
        previous_end = 0
        for candidate in events:
            if candidate.start < candidate.task.release_time:
                return False
            if candidate.end > candidate.task.due_time:
                return False
            transition = transition_time_s(
                previous_los,
                candidate.satellite,
                candidate.task,
                candidate.start,
                self._config.attitude,
            )
            if previous_end + transition > candidate.start + 1e-9:
                return False
            memory_used += candidate.task.memory_required
            memory_capacity = self._memory_capacity(satellite)
            if memory_capacity > 0 and memory_used > memory_capacity:
                return False
            previous_los = line_of_sight_vector(
                candidate.satellite,
                candidate.task,
                candidate.start,
            )
            previous_end = candidate.end
        return True

    def _to_schedule(self, solution: Solution) -> Schedule:
        schedule: Schedule = {satellite_id: [] for satellite_id in solution}
        for satellite_id, candidates in solution.items():
            previous_los: np.ndarray | None = None
            events: list[ScheduledObservation] = []
            for candidate in sorted(candidates, key=lambda item: (item.start, item.end, item.task_id)):
                transition = transition_time_s(
                    previous_los,
                    candidate.satellite,
                    candidate.task,
                    candidate.start,
                    self._config.attitude,
                )
                events.append(
                    ScheduledObservation(
                        satellite_id=satellite_id,
                        task_id=candidate.task_id,
                        start=candidate.start,
                        end=candidate.end,
                        transition_time=transition,
                        off_nadir_angle_deg=candidate.off_nadir_angle_deg,
                    ),
                )
                previous_los = line_of_sight_vector(
                    candidate.satellite,
                    candidate.task,
                    candidate.start,
                )
            schedule[satellite_id] = events
        return schedule

    def _remove_candidates(
        self,
        solution: Solution,
        to_remove: list[AlnsCandidate],
    ) -> tuple[Solution, set[int]]:
        remove_keys = {(candidate.satellite_id, candidate.task_id) for candidate in to_remove}
        destroyed: Solution = {}
        removed_task_ids: set[int] = set()
        for satellite_id, events in solution.items():
            kept = []
            for event in events:
                if (event.satellite_id, event.task_id) in remove_keys:
                    removed_task_ids.add(event.task_id)
                else:
                    kept.append(event)
            if kept:
                destroyed[satellite_id] = kept
        return destroyed, removed_task_ids

    def _remove_from_clusters(
        self,
        solution: Solution,
        clusters: list[list[AlnsCandidate]],
        count: int,
    ) -> tuple[Solution, set[int]]:
        selected: list[AlnsCandidate] = []
        for cluster in clusters:
            selected.extend(cluster)
            if len(selected) >= count:
                break
        return self._remove_candidates(solution, selected[:count])

    @staticmethod
    def _clone_solution(solution: Solution) -> Solution:
        return {satellite_id: list(events) for satellite_id, events in solution.items()}

    @staticmethod
    def _insert_candidate(solution: Solution, candidate: AlnsCandidate) -> None:
        events = solution.setdefault(candidate.satellite_id, [])
        events.append(candidate)
        events.sort(key=lambda item: (item.start, item.end, item.task_id))

    @staticmethod
    def _scheduled_candidates(solution: Solution) -> list[AlnsCandidate]:
        return [candidate for events in solution.values() for candidate in events]

    @staticmethod
    def _scheduled_task_ids(solution: Solution) -> set[int]:
        return {candidate.task_id for events in solution.values() for candidate in events}

    def _unscheduled_task_ids(self, solution: Solution) -> set[int]:
        return set(self._tasks_by_id) - self._scheduled_task_ids(solution)

    def _objective(self, solution: Solution) -> float:
        return sum(self._reward(task_id) for task_id in self._scheduled_task_ids(solution))

    def _memory_capacity(self, satellite: Satellite) -> float:
        configured = self._config.resources.memory_capacity_per_satellite
        if configured is not None:
            return configured
        return satellite.memory_capacity

    def _memory_stats(self, solution: Solution) -> dict[str, float]:
        capacities = {
            satellite_id: self._memory_capacity(satellite)
            for satellite_id, satellite in self._satellites_by_id.items()
        }
        used_by_satellite = {
            satellite_id: sum(candidate.task.memory_required for candidate in events)
            for satellite_id, events in solution.items()
        }
        total_capacity = sum(capacity for capacity in capacities.values() if capacity > 0)
        total_used = sum(used_by_satellite.values())
        violations = sum(
            1
            for satellite_id, used in used_by_satellite.items()
            if capacities.get(satellite_id, 0.0) > 0
            and used > capacities[satellite_id] + 1e-9
        )
        return {
            "alns_memory_capacity_per_satellite": float(
                self._config.resources.memory_capacity_per_satellite
                if self._config.resources.memory_capacity_per_satellite is not None
                else 0.0
            ),
            "alns_memory_total_capacity": float(total_capacity),
            "alns_memory_total_used": float(total_used),
            "alns_memory_max_satellite_used": float(
                max(used_by_satellite.values(), default=0.0),
            ),
            "alns_memory_utilization": (
                float(total_used / total_capacity)
                if total_capacity > 0
                else 0.0
            ),
            "alns_memory_violation_count": float(violations),
        }

    def _reward(self, task_id: int) -> float:
        task = self._tasks_by_id.get(task_id)
        if task is None:
            return 0.0
        return float(getattr(task, "priority", 1.0))

    def _removal_size(self, solution: Solution) -> int:
        scheduled = len(self._scheduled_candidates(solution))
        if scheduled == 0:
            return 1
        return max(1, int(math.ceil(scheduled * self._settings.removal_fraction)))

    def _candidate_conflict_count(self, solution: Solution, candidate: AlnsCandidate) -> int:
        return sum(
            1
            for event in solution.get(candidate.satellite_id, [])
            if event.task_id != candidate.task_id
            and not (candidate.end <= event.start or event.end <= candidate.start)
        )

    def _task_conflict_score(self, solution: Solution, task_id: int) -> float:
        candidates = self._candidates_by_task.get(task_id, [])
        if not candidates:
            return float("inf")
        return sum(self._candidate_conflict_count(solution, candidate) for candidate in candidates) / len(candidates)

    @staticmethod
    def _candidates_by_orbit(solution: Solution) -> dict[int, list[AlnsCandidate]]:
        by_orbit: dict[int, list[AlnsCandidate]] = defaultdict(list)
        for candidate in AlnsScheduler._scheduled_candidates(solution):
            by_orbit[candidate.satellite.orbit_id].append(candidate)
        return dict(by_orbit)

    def _select_operator(self, weights: dict[str, float]) -> str:
        total = sum(max(0.0, weight) for weight in weights.values())
        if total <= 0:
            return self._rng.choice(list(weights))
        threshold = self._rng.random() * total
        cumulative = 0.0
        for name, weight in weights.items():
            cumulative += max(0.0, weight)
            if cumulative >= threshold:
                return name
        return next(reversed(weights))

    def _update_weights(
        self,
        weights: dict[str, float],
        scores: dict[str, float],
    ) -> None:
        total_score = sum(scores.values())
        reaction = self._settings.reaction_factor
        if total_score <= 0:
            return
        for name in weights:
            segment_share = scores[name] / total_score
            weights[name] = (1.0 - reaction) * weights[name] + reaction * segment_share
