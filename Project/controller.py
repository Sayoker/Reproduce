from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from algorithms import SCHEDULERS
from config import SchedulerConfig
from experiments.artifacts import plot_summary, write_json, write_summary
from data import (
    Constellation,
    RuntimeBreakdown,
    Schedule,
    SchedulerResult,
    TaskSet,
)
from evaluators import evaluate


@dataclass(frozen=True)
class ExperimentPaths:
    output: Path
    summary_output: Path | None = None
    plot_output: Path | None = None


class Controller:
    def __init__(
        self,
        *,
        constellation: Constellation,
        taskset: TaskSet,
        config: SchedulerConfig,
        constellation_path: str,
        taskset_path: str,
    ) -> None:
        self._constellation = constellation
        self._taskset = taskset
        self._config = config
        self._constellation_path = constellation_path
        self._taskset_path = taskset_path

    @classmethod
    def from_files(
        cls,
        *,
        constellation_path: str,
        taskset_path: str,
        config: SchedulerConfig,
    ) -> "Controller":
        return cls(
            constellation=Constellation.load(constellation_path),
            taskset=TaskSet.load(taskset_path),
            config=config,
            constellation_path=constellation_path,
            taskset_path=taskset_path,
        )

    def run(
        self,
        *,
        algorithm: str | list[str],
        paths: ExperimentPaths,
        date_scope: bool = True,
    ) -> list[dict[str, Any]]:
        paths = self.prepare_paths(paths) if date_scope else paths
        algorithm_names = self._algorithm_names(algorithm)
        directory_output = not isinstance(algorithm, str) or algorithm == "all"
        output_dir = self._resolve_output_dir(paths.output, directory_output)

        rows: list[dict[str, Any]] = []
        for algorithm_name in algorithm_names:
            scheduler = SCHEDULERS[algorithm_name](self._config)
            start_time = time.perf_counter()
            raw_result = scheduler.run(self._constellation, self._taskset)
            execution_time_s = time.perf_counter() - start_time
            result = self._normalize_scheduler_result(
                raw_result,
                scheduler=scheduler,
                execution_time_s=execution_time_s,
            )
            metrics = evaluate(result.schedule, self._taskset, self._constellation)
            metrics["execution_time_s"] = execution_time_s
            rows.append(
                {
                    "algorithm": algorithm_name,
                    **metrics,
                    **self._summary_runtime_fields(result.runtime),
                    **self._summary_stat_fields(result.stats),
                },
            )

            output_path = self._resolve_schedule_path(
                paths.output,
                output_dir,
                directory_output,
                algorithm_name,
            )
            write_json(
                output_path,
                self._build_output(
                    algorithm_name,
                    metrics,
                    result,
                ),
            )

        summary_path = paths.summary_output or output_dir / "metrics_summary.csv"
        write_summary(summary_path, rows)

        plot_path = paths.plot_output or output_dir / "metrics_summary.png"
        plot_summary(plot_path, rows)

        return rows

    def _build_output(
        self,
        algorithm: str,
        metrics: dict[str, float],
        result: SchedulerResult,
    ) -> dict[str, Any]:
        return {
            "inputs": {
                "constellation": self._constellation_path,
                "taskset": self._taskset_path,
                "downlink": self._config.resources.downlink_path,
            },
            "algorithm": algorithm,
            "config": {
                "max_off_nadir_deg": self._config.attitude.max_off_nadir_deg,
                "max_slew_rate_deg_s": self._config.attitude.max_slew_rate_deg_s,
                "settling_time_s": self._config.attitude.settling_time_s,
                "initial_slew_from_nadir": self._config.attitude.initial_slew_from_nadir,
                "scan_step_s": self._config.scan_step_s,
                "horizon_s": self._config.horizon_s,
                "fulfillments": {
                    "max_per_pair": self._config.fulfillments.max_per_pair,
                },
                "gnd_nss": {
                    "rho": self._config.gnd_nss.rho,
                    "iterations": self._config.gnd_nss.iterations,
                    "unassign_probability": self._config.gnd_nss.unassign_probability,
                    "seed": self._config.gnd_nss.seed,
                    "initial_solution": self._config.gnd_nss.initial_solution,
                },
                "eagi": {
                    "backend": self._config.eagi.backend,
                    "resolution_deg": self._config.eagi.resolution_deg,
                },
                "resources": {
                    "downlink_path": self._config.resources.downlink_path,
                },
            },
            "metrics": metrics,
            "algorithm_stats": result.stats,
            "diagnostics": result.diagnostics,
            "runtime_breakdown": result.runtime.to_dict(),
            "satellite_schedules": self._schedule_to_dict(result.schedule),
        }

    @staticmethod
    def _normalize_scheduler_result(
        raw_result: Schedule | SchedulerResult,
        *,
        scheduler: Any,
        execution_time_s: float,
    ) -> SchedulerResult:
        if isinstance(raw_result, SchedulerResult):
            runtime = raw_result.runtime
            if runtime.total_s == 0.0:
                runtime = RuntimeBreakdown(
                    total_s=execution_time_s,
                    fulfillment_generation_s=runtime.fulfillment_generation_s,
                    scheduler_search_s=runtime.scheduler_search_s,
                )
            return SchedulerResult(
                schedule=raw_result.schedule,
                stats=raw_result.stats,
                diagnostics=raw_result.diagnostics,
                runtime=runtime,
            )

        return SchedulerResult(
            schedule=raw_result,
            stats=getattr(scheduler, "last_stats", {}) or {},
            runtime=RuntimeBreakdown(total_s=execution_time_s),
        )

    @staticmethod
    def _summary_runtime_fields(runtime: RuntimeBreakdown) -> dict[str, float]:
        return {
            "runtime_total_s": runtime.total_s,
            "runtime_fulfillment_generation_s": runtime.fulfillment_generation_s,
            "runtime_scheduler_search_s": runtime.scheduler_search_s,
        }

    @staticmethod
    def _summary_stat_fields(stats: dict[str, Any]) -> dict[str, Any]:
        return {
            f"stat_{key}": value
            for key, value in stats.items()
            if isinstance(value, (int, float, str, bool)) or value is None
        }

    @staticmethod
    def _schedule_to_dict(schedule: Schedule) -> dict[str, list[dict[str, Any]]]:
        return {
            str(satellite_id): [event.to_dict() for event in events]
            for satellite_id, events in schedule.items()
        }

    @classmethod
    def prepare_paths(cls, paths: ExperimentPaths) -> ExperimentPaths:
        output = cls._date_scoped_path(paths.output)
        run_dir = cls._next_run_dir(output)
        return ExperimentPaths(
            output=cls._run_scoped_path(output, run_dir),
            summary_output=(
                cls._run_scoped_path(cls._date_scoped_path(paths.summary_output), run_dir)
                if paths.summary_output is not None
                else None
            ),
            plot_output=(
                cls._run_scoped_path(cls._date_scoped_path(paths.plot_output), run_dir)
                if paths.plot_output is not None
                else None
            ),
        )

    @staticmethod
    def _date_scoped_path(path: Path) -> Path:
        date_folder = Controller._date_folder_name(date.today())
        parts = path.parts
        if "outputs" in parts:
            output_index = parts.index("outputs")
            date_index = output_index + 1
            if (
                date_index < len(parts)
                and Controller._is_date_folder(parts[date_index])
            ):
                return path
            return Path(*parts[:date_index], date_folder, *parts[date_index:])
        return path.parent / date_folder / path.name

    @staticmethod
    def _next_run_dir(path: Path) -> Path:
        date_dir = Controller._date_dir_for_path(path)
        existing_run_ids = [
            int(child.name)
            for child in date_dir.iterdir()
            if child.is_dir() and child.name.isdigit()
        ] if date_dir.exists() else []
        return date_dir / str(max(existing_run_ids, default=0) + 1)

    @staticmethod
    def _date_dir_for_path(path: Path) -> Path:
        parts = path.parts
        for index, part in enumerate(parts):
            if Controller._is_date_folder(part):
                return Path(*parts[: index + 1])
        return path.parent

    @staticmethod
    def _run_scoped_path(path: Path, run_dir: Path) -> Path:
        parts = path.parts
        for index, part in enumerate(parts):
            if Controller._is_date_folder(part):
                next_index = index + 1
                if next_index < len(parts) and parts[next_index].isdigit():
                    return path
                return run_dir / Path(*parts[next_index:])
        return run_dir / path.name

    @staticmethod
    def _date_folder_name(day: date) -> str:
        return f"{day.year}.{day.month}.{day.day}"

    @staticmethod
    def _is_date_folder(name: str) -> bool:
        return re.fullmatch(r"\d{4}\.\d{1,2}\.\d{1,2}", name) is not None

    @staticmethod
    def _algorithm_names(algorithm: str | list[str]) -> list[str]:
        if algorithm == "all":
            return list(SCHEDULERS.keys())
        if isinstance(algorithm, str):
            return [algorithm]
        return list(algorithm)

    @staticmethod
    def _resolve_output_dir(output_path: Path, directory_output: bool) -> Path:
        if directory_output:
            output_dir = (
                output_path.with_suffix("") if output_path.suffix else output_path
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            return output_dir
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path.parent

    @staticmethod
    def _resolve_schedule_path(
        output_path: Path,
        output_dir: Path,
        directory_output: bool,
        algorithm_name: str,
    ) -> Path:
        if directory_output:
            return output_dir / f"{algorithm_name}.json"
        return output_path
