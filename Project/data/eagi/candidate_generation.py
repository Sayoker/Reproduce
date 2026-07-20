from __future__ import annotations

from dataclasses import dataclass
from collections import Counter, defaultdict
import time

from config import SchedulerConfig
from data.models import Constellation, TaskSet
from data.models.constellations import Satellite
from data.services.geometry import is_observable
from data.services.orbit_state import OrbitStateProvider

from .coverage import GridCoverageSample, build_coverage_samples
from .fulfillments import GridFulfillment
from .grid import GridId
from .h3_grid import H3GridSystem
from .simple_grid import SimpleGridSystem
from .task_mapping import GridTaskDemand, map_tasks_to_grid, task_grid_stats
from .trajectory import build_subpoint_track


@dataclass(frozen=True)
class CoverageCacheEntry:
    samples: tuple[GridCoverageSample, ...]
    track_sample_count: int
    coverage_sample_count: int
    covered_grid_count: int


CoverageCacheKey = tuple[object, ...]

_COVERAGE_CACHE: dict[CoverageCacheKey, CoverageCacheEntry] = {}


class GeometryFullCandidateIndex:
    def __init__(
        self,
        config: SchedulerConfig,
        orbit_state_provider: OrbitStateProvider | None = None,
    ) -> None:
        self._config = config
        self._orbit_state_provider = orbit_state_provider
        self._grid = _grid_system(config)
        self._max_per_pair = max(1, config.fulfillments.max_per_pair)
        self._limit_per_pair = config.fulfillments.limit_per_pair
        self._demands: dict[int, GridTaskDemand] = {}
        self._by_task: dict[int, list[GridFulfillment]] = defaultdict(list)
        self._by_satellite: dict[int, list[GridFulfillment]] = defaultdict(list)
        self._stats: dict[str, float | str] = {}
        self._coverage_samples: tuple[GridCoverageSample, ...] = ()

    def build(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> "GeometryFullCandidateIndex":
        self._demands = map_tasks_to_grid(taskset, self._grid)
        geometry_checks = 0
        refined_hits = 0

        for satellite in constellation.sort():
            for task in taskset:
                if satellite.sensor.type_ != task.sensor_type:
                    continue
                latest = min(task.due_time - task.duration, self._config.horizon_s)
                if task.release_time > latest:
                    continue
                demand = self._demands[task.id_]
                pair_count = 0
                for time_s in range(
                    task.release_time,
                    latest + 1,
                    self._config.scan_step_s,
                ):
                    geometry_checks += 1
                    observable, off_nadir_deg = is_observable(
                        satellite,
                        task,
                        time_s,
                        self._config.attitude,
                        self._orbit_state_provider,
                    )
                    if not observable:
                        continue
                    refined_hits += 1
                    candidate = GridFulfillment(
                        satellite_id=satellite.id_,
                        task_id=task.id_,
                        grid_id=demand.grid_id,
                        start=time_s,
                        end=time_s + task.duration,
                        transition_time=0.0,
                        off_nadir_angle_deg=off_nadir_deg,
                        reward=task.priority,
                        resource_cost=task.memory_required,
                    )
                    self._by_task[task.id_].append(candidate)
                    self._by_satellite[satellite.id_].append(candidate)
                    pair_count += 1
                    if self._limit_per_pair and pair_count >= self._max_per_pair:
                        break

        for candidates in self._by_task.values():
            candidates.sort(key=GridFulfillmentIndexSortKey)
        for candidates in self._by_satellite.values():
            candidates.sort(key=GridFulfillmentIndexSortKey)

        candidate_count = sum(len(candidates) for candidates in self._by_task.values())
        candidate_task_count = sum(1 for candidates in self._by_task.values() if candidates)
        self._stats = {
            "candidate_source": "geometry_full",
            "geometry_check_count": float(geometry_checks),
            "refined_hit_count": float(refined_hits),
            "candidate_task_count": float(candidate_task_count),
            "candidate_count": float(candidate_count),
            "candidate_limit_per_pair": float(self._limit_per_pair),
            "candidate_max_per_pair": float(self._max_per_pair),
            **task_grid_stats(self._demands),
        }
        return self

    def candidates_for_task(self, task_id: int) -> list[GridFulfillment]:
        return self._by_task.get(task_id, [])

    @property
    def stats(self) -> dict[str, float | str]:
        return self._stats


class GridCoverageCandidateIndex:
    def __init__(
        self,
        config: SchedulerConfig,
        orbit_state_provider: OrbitStateProvider | None = None,
        timing_sink: dict[str, float] | None = None,
    ) -> None:
        self._config = config
        self._orbit_state_provider = orbit_state_provider
        self._timing_sink = timing_sink
        self._grid = _grid_system(config)
        self._max_per_pair = max(1, config.fulfillments.max_per_pair)
        self._limit_per_pair = config.fulfillments.limit_per_pair
        self._demands: dict[int, GridTaskDemand] = {}
        self._by_task: dict[int, list[GridFulfillment]] = defaultdict(list)
        self._by_satellite: dict[int, list[GridFulfillment]] = defaultdict(list)
        self._covered_grid_counts: Counter[GridId] = Counter()
        self._stats: dict[str, float | str] = {}

    def build(
        self,
        constellation: Constellation,
        taskset: TaskSet,
    ) -> "GridCoverageCandidateIndex":
        build_started = time.perf_counter() if self._timing_sink is not None else 0.0
        phase_started = build_started
        self._demands = map_tasks_to_grid(taskset, self._grid)
        if self._timing_sink is not None:
            self._timing_sink.clear()
            self._timing_sink["task_grid_mapping_s"] = time.perf_counter() - phase_started
            phase_started = time.perf_counter()
        tasks_by_grid: dict[GridId, list[int]] = defaultdict(list)
        task_by_id = {task.id_: task for task in taskset}
        for demand in self._demands.values():
            for grid_id in self._grid.neighbor_cell_ids(
                demand.grid_id,
                self._config.eagi.task_neighbor_radius,
            ):
                tasks_by_grid[grid_id].append(demand.task_id)
        if self._timing_sink is not None:
            self._timing_sink["task_grid_index_s"] = time.perf_counter() - phase_started
            phase_started = time.perf_counter()

        coarse_hits = 0
        coarse_observations: dict[tuple[int, int], dict[int, GridId]] = defaultdict(dict)
        geometry_checks = 0
        refined_hits = 0
        coverage_entry, cache_hit = _coverage_cache_entry(
            constellation,
            self._grid,
            self._config,
            self._orbit_state_provider,
        )
        self._coverage_samples = coverage_entry.samples
        if self._timing_sink is not None:
            self._timing_sink["coverage_generation_s"] = time.perf_counter() - phase_started
            phase_started = time.perf_counter()

        for coverage in coverage_entry.samples:
            self._covered_grid_counts.update(coverage.covered_grid_ids)
            for grid_id in coverage.covered_grid_ids:
                for task_id in tasks_by_grid.get(grid_id, []):
                    task = task_by_id[task_id]
                    if not (
                        task.release_time
                        <= coverage.time_s
                        <= task.due_time - task.duration
                    ):
                        continue
                    coarse_hits += 1
                    coarse_observations[(coverage.satellite_id, task_id)].setdefault(
                        coverage.time_s,
                        self._demands[task_id].grid_id,
                    )
        if self._timing_sink is not None:
            self._timing_sink["coarse_screening_s"] = time.perf_counter() - phase_started
            phase_started = time.perf_counter()

        satellites = dict(constellation.items())
        if self._orbit_state_provider is not None:
            times_by_satellite: dict[int, set[int]] = defaultdict(set)
            for (satellite_id, task_id), coarse_times in coarse_observations.items():
                task = task_by_id[task_id]
                latest = min(task.due_time - task.duration, self._config.horizon_s)
                for coarse_time_s in coarse_times:
                    times_by_satellite[satellite_id].update(
                        _refinement_times(
                            coarse_time_s,
                            task.release_time,
                            latest,
                            self._config,
                        )
                    )
            self._orbit_state_provider.prepare_states(
                [
                    (satellites[satellite_id], tuple(sorted(times)))
                    for satellite_id, times in sorted(times_by_satellite.items())
                ]
            )
        if self._timing_sink is not None:
            self._timing_sink["refinement_state_preparation_s"] = time.perf_counter() - phase_started
            phase_started = time.perf_counter()
        seen_candidates: set[tuple[int, int, int]] = set()
        for satellite_id, task_id in sorted(coarse_observations):
            pair_count = 0
            satellite = satellites[satellite_id]
            task = task_by_id[task_id]
            latest = min(task.due_time - task.duration, self._config.horizon_s)
            if task.release_time > latest:
                continue
            for time_s, grid_id in sorted(coarse_observations[(satellite_id, task_id)].items()):
                stop_pair = False
                for refine_time_s in _refinement_times(
                    time_s,
                    task.release_time,
                    latest,
                    self._config,
                ):
                    geometry_checks += 1
                    observable, off_nadir_deg = is_observable(
                        satellite,
                        task,
                        refine_time_s,
                        self._config.attitude,
                        self._orbit_state_provider,
                    )
                    if not observable:
                        continue
                    key = (satellite_id, task_id, refine_time_s)
                    if key in seen_candidates:
                        continue
                    seen_candidates.add(key)
                    refined_hits += 1
                    candidate = GridFulfillment(
                        satellite_id=satellite.id_,
                        task_id=task.id_,
                        grid_id=grid_id,
                        start=refine_time_s,
                        end=refine_time_s + task.duration,
                        transition_time=0.0,
                        off_nadir_angle_deg=off_nadir_deg,
                        reward=task.priority,
                        resource_cost=task.memory_required,
                        coarse_time_s=time_s,
                    )
                    self._by_task[task.id_].append(candidate)
                    self._by_satellite[satellite.id_].append(candidate)
                    pair_count += 1
                    if self._limit_per_pair and pair_count >= self._max_per_pair:
                        stop_pair = True
                        break
                if stop_pair:
                    break
        if self._timing_sink is not None:
            self._timing_sink["local_geometry_refinement_s"] = time.perf_counter() - phase_started
            phase_started = time.perf_counter()

        for candidates in self._by_task.values():
            candidates.sort(key=GridFulfillmentIndexSortKey)
        for candidates in self._by_satellite.values():
            candidates.sort(key=GridFulfillmentIndexSortKey)
        if self._timing_sink is not None:
            self._timing_sink["candidate_sorting_s"] = time.perf_counter() - phase_started

        candidate_count = sum(len(candidates) for candidates in self._by_task.values())
        candidate_task_count = sum(1 for candidates in self._by_task.values() if candidates)
        self._stats = {
            "candidate_source": "eagi_coverage",
            "geometry_check_count": float(geometry_checks),
            "refined_hit_count": float(refined_hits),
            "candidate_task_count": float(candidate_task_count),
            "candidate_count": float(candidate_count),
            "candidate_limit_per_pair": float(self._limit_per_pair),
            "candidate_max_per_pair": float(self._max_per_pair),
            "eagi_backend": self._config.eagi.backend,
            "eagi_h3_resolution": float(self._config.eagi.h3_resolution),
            "eagi_h3_coverage_ring_extra": float(
                self._config.eagi.h3_coverage_ring_extra,
            ),
            "eagi_resolution_deg": float(self._config.eagi.resolution_deg),
            "eagi_task_neighbor_radius": float(self._config.eagi.task_neighbor_radius),
            "eagi_candidate_refinement_step_s": float(
                self._config.eagi.candidate_refinement_step_s,
            ),
            "eagi_candidate_refinement_window_s": float(
                _refinement_window_s(self._config),
            ),
            "eagi_candidate_source": "coverage_grid",
            "eagi_coverage_cache_hit": float(cache_hit),
            "eagi_coverage_cache_size": float(len(_COVERAGE_CACHE)),
            "eagi_track_sample_count": float(coverage_entry.track_sample_count),
            "eagi_coverage_sample_count": float(coverage_entry.coverage_sample_count),
            "eagi_covered_grid_count": float(coverage_entry.covered_grid_count),
            "eagi_coarse_hit_count": float(coarse_hits),
            "eagi_coarse_pair_count": float(len(coarse_observations)),
            "eagi_coarse_observation_count": float(
                sum(len(times) for times in coarse_observations.values()),
            ),
            "eagi_refined_hit_count": float(refined_hits),
            "eagi_candidate_task_count": float(candidate_task_count),
            "eagi_candidate_count": float(candidate_count),
            **task_grid_stats(self._demands),
        }
        if self._timing_sink is not None:
            self._timing_sink["candidate_build_total_s"] = time.perf_counter() - build_started
        return self

    def candidates_for_task(self, task_id: int) -> list[GridFulfillment]:
        return self._by_task.get(task_id, [])

    @property
    def stats(self) -> dict[str, float | str]:
        return self._stats

    @property
    def coverage_samples(self) -> tuple[GridCoverageSample, ...]:
        return self._coverage_samples


def GridFulfillmentIndexSortKey(candidate: GridFulfillment) -> tuple[float, ...]:
    return (
        candidate.end,
        candidate.start,
        candidate.off_nadir_angle_deg,
        candidate.satellite_id,
    )


def _refinement_times(
    coarse_time_s: int,
    earliest: int,
    latest: int,
    config: SchedulerConfig,
) -> list[int]:
    step_s = config.eagi.candidate_refinement_step_s
    if step_s <= 0:
        return [coarse_time_s] if earliest <= coarse_time_s <= latest else []

    window_s = _refinement_window_s(config)
    start = max(earliest, coarse_time_s - window_s)
    end = min(latest, coarse_time_s + window_s)
    if start > end:
        return []

    offset = (start - earliest) % step_s
    first = start if offset == 0 else start + (step_s - offset)
    if first > end:
        return []
    return list(range(first, end + 1, step_s))


def _refinement_window_s(config: SchedulerConfig) -> int:
    configured = config.eagi.candidate_refinement_window_s
    if configured > 0:
        return configured
    if config.eagi.candidate_refinement_step_s > 0:
        return max(1, config.scan_step_s // 2)
    return 0


def clear_coverage_cache() -> None:
    _COVERAGE_CACHE.clear()


def _coverage_cache_entry(
    constellation: Constellation,
    grid,
    config: SchedulerConfig,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> tuple[CoverageCacheEntry, bool]:
    key = _coverage_cache_key(constellation, grid, config, orbit_state_provider)
    entry = _COVERAGE_CACHE.get(key)
    if entry is not None:
        return entry, True

    samples: list[GridCoverageSample] = []
    covered_grid_counts: Counter[GridId] = Counter()
    track_sample_count = 0

    for satellite in constellation.sort():
        track = build_subpoint_track(
            satellite,
            grid,
            config.horizon_s,
            config.scan_step_s,
            orbit_state_provider,
        )
        coverages = build_coverage_samples(
            satellite,
            grid,
            track,
            max_off_nadir_deg=config.attitude.max_off_nadir_deg,
        )
        track_sample_count += len(track)
        samples.extend(coverages)
        for coverage in coverages:
            covered_grid_counts.update(coverage.covered_grid_ids)

    entry = CoverageCacheEntry(
        samples=tuple(samples),
        track_sample_count=track_sample_count,
        coverage_sample_count=len(samples),
        covered_grid_count=len(covered_grid_counts),
    )
    _COVERAGE_CACHE[key] = entry
    return entry, False


def _coverage_cache_key(
    constellation: Constellation,
    grid,
    config: SchedulerConfig,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> CoverageCacheKey:
    return (
        config.eagi.backend,
        _grid_resolution_key(grid),
        config.horizon_s,
        config.scan_step_s,
        config.attitude.max_off_nadir_deg,
        (
            "legacy-two-body-v1"
            if orbit_state_provider is None
            else orbit_state_provider.cache_fingerprint
        ),
        tuple(_satellite_cache_key(satellite) for satellite in constellation.sort()),
    )


def _grid_system(config: SchedulerConfig):
    if config.eagi.backend == "simple":
        return SimpleGridSystem(config.eagi.resolution_deg)
    if config.eagi.backend == "h3":
        return H3GridSystem(
            config.eagi.h3_resolution,
            coverage_ring_extra=config.eagi.h3_coverage_ring_extra,
        )
    raise ValueError(f"unsupported EAGI backend: {config.eagi.backend}")


def _grid_resolution_key(grid) -> object:
    if isinstance(grid, SimpleGridSystem):
        return grid.resolution_deg
    if isinstance(grid, H3GridSystem):
        return (grid.resolution, grid.coverage_ring_extra)
    return ""


def _satellite_cache_key(satellite: Satellite) -> tuple[object, ...]:
    orbit = satellite.orbit
    return (
        satellite.id_,
        orbit.id_,
        orbit.semi_major_axis,
        orbit.eccentricity,
        orbit.inclination,
        orbit.right_ascension_of_the_ascending_node,
        orbit.argument_of_perigee,
        satellite.true_anomaly,
        satellite.sensor.type_,
        satellite.sensor.enabled,
        satellite.sensor.half_field_of_view,
    )
