from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from data.models import SensorType
from data.models import TaskSet

from .grid import GridId


@dataclass(frozen=True)
class GridTaskDemand:
    task_id: int
    grid_id: GridId
    level: int
    release_time: int
    due_time: int
    duration: int
    sensor_type: SensorType
    memory_required: float


def map_tasks_to_grid(
    taskset: TaskSet,
    grid,
) -> dict[int, GridTaskDemand]:
    demands: dict[int, GridTaskDemand] = {}
    for task in taskset:
        cell = grid.cell(task.coordinate)
        demands[task.id_] = GridTaskDemand(
            task_id=task.id_,
            grid_id=cell.id_,
            level=cell.level,
            release_time=task.release_time,
            due_time=task.due_time,
            duration=task.duration,
            sensor_type=task.sensor_type,
            memory_required=task.memory_required,
        )
    return demands


def task_grid_stats(demands: dict[int, GridTaskDemand]) -> dict[str, float | str]:
    counts = Counter(demand.grid_id for demand in demands.values())
    hotspot_grid_id, hotspot_count = counts.most_common(1)[0] if counts else ("", 0)
    return {
        "eagi_task_count": float(len(demands)),
        "eagi_task_grid_count": float(len(counts)),
        "eagi_avg_tasks_per_grid": (
            len(demands) / len(counts) if counts else 0.0
        ),
        "eagi_hotspot_grid_id": hotspot_grid_id,
        "eagi_hotspot_task_count": float(hotspot_count),
    }
