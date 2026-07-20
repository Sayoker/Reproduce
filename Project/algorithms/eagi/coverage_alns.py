from __future__ import annotations

from collections import Counter, defaultdict

from config import SchedulerConfig
from data import Constellation, TaskSet
from data.eagi import GridCoverageCandidateIndex
from data.eagi.h3_grid import H3GridSystem
from data.eagi.simple_grid import SimpleGridSystem

from algorithms.metaheuristics.alns import (
    AlnsCandidate,
    AlnsScheduler,
    InsertionOperator,
    RemovalOperator,
    Solution,
)


class EagiCoverageAlnsScheduler(AlnsScheduler):
    name = "eagi_coverage_alns"

    def __init__(self, config: SchedulerConfig) -> None:
        super().__init__(config)

    def _build_candidates(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> dict[int, list[AlnsCandidate]]:
        index = GridCoverageCandidateIndex(self._config).build(constellation, taskset)
        self._candidate_source_stats = {
            f"eagi_{key}": value
            for key, value in index.stats.items()
        }
        satellites = dict(constellation.items())
        tasks = {task.id_: task for task in taskset}
        by_task: dict[int, list[AlnsCandidate]] = defaultdict(list)
        for task in taskset:
            for candidate in index.candidates_for_task(task.id_):
                by_task[task.id_].append(
                    AlnsCandidate(
                        satellite=satellites[candidate.satellite_id],
                        task=tasks[candidate.task_id],
                        start=candidate.start,
                        end=candidate.end,
                        off_nadir_angle_deg=candidate.off_nadir_angle_deg,
                        grid_id=candidate.grid_id,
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


class EagiCellPriorityAlnsScheduler(EagiCoverageAlnsScheduler):
    name = "eagi_cell_priority_alns"

    def __init__(self, config: SchedulerConfig) -> None:
        super().__init__(config)
        self._task_grid_ids: dict[int, str] = {}
        self._grid_task_counts: Counter[str] = Counter()

    def _build_candidates(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> dict[int, list[AlnsCandidate]]:
        by_task = super()._build_candidates(constellation, taskset)
        self._task_grid_ids = {
            task_id: candidates[0].grid_id
            for task_id, candidates in by_task.items()
            if candidates and candidates[0].grid_id is not None
        }
        self._grid_task_counts = Counter(self._task_grid_ids.values())
        hotspot_grid_id, hotspot_task_count = (
            self._grid_task_counts.most_common(1)[0]
            if self._grid_task_counts
            else ("", 0)
        )
        self._candidate_source_stats.update(
            {
                "eagi_planning_strategy": "cell_priority",
                "eagi_planning_grid_task_count": float(len(self._grid_task_counts)),
                "eagi_planning_hotspot_grid_id": hotspot_grid_id,
                "eagi_planning_hotspot_task_count": float(hotspot_task_count),
            },
        )
        return by_task

    def _initial_solution(self, taskset: TaskSet) -> Solution:
        solution: Solution = {}
        for task in sorted(taskset, key=self._cell_priority_task_key):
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
        for task_id in sorted(task_ids, key=self._cell_priority_task_id_key):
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

    def _cell_priority_task_key(self, task) -> tuple[float, ...]:
        return (
            -self._reward(task.id_),
            -float(self._grid_task_counts.get(self._task_grid_ids.get(task.id_, ""), 0)),
            float(self._candidate_counts.get(task.id_, 0)),
            float(task.release_time),
            float(task.due_time),
            float(task.id_),
        )

    def _cell_priority_task_id_key(self, task_id: int) -> tuple[float, ...]:
        task = self._tasks_by_id[task_id]
        return self._cell_priority_task_key(task)


class EagiCellNeighborhoodAlnsScheduler(EagiCellPriorityAlnsScheduler):
    name = "eagi_cell_neighborhood_alns"

    def __init__(self, config: SchedulerConfig) -> None:
        super().__init__(config)
        self._grid = _grid_system(config)
        self._planning_neighbor_radius = config.eagi.planning_neighbor_radius

    def _build_candidates(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> dict[int, list[AlnsCandidate]]:
        by_task = super()._build_candidates(constellation, taskset)
        self._candidate_source_stats.update(
            {
                "eagi_planning_strategy": "cell_neighborhood",
                "eagi_planning_neighbor_radius": float(
                    self._planning_neighbor_radius,
                ),
            },
        )
        return by_task

    def _removal_operators(self) -> dict[str, RemovalOperator]:
        operators = super()._removal_operators()
        operators["cell_neighborhood_removal"] = self._cell_neighborhood_removal
        return operators

    def _insertion_operators(self) -> dict[str, InsertionOperator]:
        operators = super()._insertion_operators()
        operators["cell_neighborhood_insertion"] = self._cell_neighborhood_insertion
        return operators

    def _cell_neighborhood_removal(
        self,
        solution: Solution,
        count: int,
    ) -> tuple[Solution, set[int]]:
        scheduled = [
            candidate
            for candidate in self._scheduled_candidates(solution)
            if candidate.grid_id is not None
        ]
        if not scheduled:
            return self._random_removal(solution, count)

        grid_counts = Counter(candidate.grid_id for candidate in scheduled)
        hotspot_count = max(grid_counts.values())
        hotspot_candidates = [
            candidate
            for candidate in scheduled
            if grid_counts[candidate.grid_id] == hotspot_count
        ]
        seed = self._rng.choice(hotspot_candidates)
        neighborhood = self._grid.neighbor_cell_ids(
            seed.grid_id,
            self._planning_neighbor_radius,
        )
        selected = [
            candidate
            for candidate in scheduled
            if candidate.grid_id in neighborhood
        ]
        selected.sort(
            key=lambda candidate: (
                self._reward(candidate.task_id),
                abs(candidate.start - seed.start),
                candidate.start,
                candidate.task_id,
            ),
        )
        if len(selected) < count:
            selected_ids = {candidate.task_id for candidate in selected}
            fallback = [
                candidate
                for candidate in self._conflict_ordered_candidates(solution)
                if candidate.task_id not in selected_ids
            ]
            selected.extend(fallback[: count - len(selected)])
        return self._remove_candidates(solution, selected[:count])

    def _cell_neighborhood_insertion(
        self,
        solution: Solution,
        task_ids: set[int],
    ) -> Solution:
        repaired = self._clone_solution(solution)
        target_grid = self._densest_grid(task_ids)
        neighborhood = (
            self._grid.neighbor_cell_ids(target_grid, self._planning_neighbor_radius)
            if target_grid is not None
            else set()
        )
        for task_id in sorted(
            task_ids,
            key=lambda item: (
                0 if self._task_grid_ids.get(item) in neighborhood else 1,
                *self._cell_priority_task_id_key(item),
            ),
        ):
            insertion = self._best_insertion(
                repaired,
                task_id,
                key=lambda candidate: (
                    0 if candidate.grid_id in neighborhood else 1,
                    -self._reward(candidate.task_id),
                    candidate.start,
                    candidate.off_nadir_angle_deg,
                ),
            )
            if insertion is not None:
                self._insert_candidate(repaired, insertion)
        return repaired

    def _densest_grid(self, task_ids: set[int]) -> str | None:
        counts = Counter(
            self._task_grid_ids[task_id]
            for task_id in task_ids
            if task_id in self._task_grid_ids
        )
        if not counts:
            return None
        return max(counts, key=lambda grid_id: (counts[grid_id], grid_id))

    def _conflict_ordered_candidates(self, solution: Solution) -> list[AlnsCandidate]:
        return sorted(
            self._scheduled_candidates(solution),
            key=lambda candidate: self._candidate_conflict_count(solution, candidate),
            reverse=True,
        )


def _grid_system(config: SchedulerConfig):
    if config.eagi.backend == "simple":
        return SimpleGridSystem(config.eagi.resolution_deg)
    if config.eagi.backend == "h3":
        return H3GridSystem(
            config.eagi.h3_resolution,
            config.eagi.h3_coverage_ring_extra,
        )
    raise ValueError(f"unsupported EAGI backend: {config.eagi.backend}")
