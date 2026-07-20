from __future__ import annotations

from data import Constellation, Schedule, TaskSet

METRIC_KEYS = [
    "num_tasks",
    "num_completed",
    "CR",
    "WCR",
    "priority_score",
    "PCR",
    "TAT",
    "PC",
    "execution_time_s",
    "duplicate_task_count",
    "satellite_utilization",
]


def evaluate(
    schedule: Schedule,
    taskset: TaskSet,
    constellation: Constellation | None = None,
) -> dict[str, float]:
    events = [event for events in schedule.values() for event in events]
    completed_task_ids = {event.task_id for event in events}
    duplicate_task_count = len(events) - len(completed_task_ids)
    tasks_by_id = {task.id_: task for task in taskset}
    satellites_by_id = dict(constellation.items()) if constellation is not None else {}

    total_tasks = len(taskset)
    total_duration = sum(task.duration for task in taskset)
    completed_duration = sum(
        task.duration for task in taskset if task.id_ in completed_task_ids
    )
    total_priority = sum(float(getattr(task, "priority", 1.0)) for task in taskset)
    completed_priority = sum(
        float(getattr(task, "priority", 1.0))
        for task in taskset
        if task.id_ in completed_task_ids
    )

    turnaround_times = []
    for event in events:
        task = tasks_by_id[event.task_id]
        turnaround_times.append(event.end - task.release_time)

    total_observation_duration = sum(event.end - event.start for event in events)

    power_consumption = 0.0
    if constellation is not None:
        for event in events:
            satellite = satellites_by_id[event.satellite_id]
            power_consumption += (event.end - event.start) * satellite.sensor.power

    taskset_horizon = (
        max((task.due_time for task in taskset), default=0)
        - min((task.release_time for task in taskset), default=0)
    )
    satellite_capacity_time = (
        len(constellation) * taskset_horizon
        if constellation is not None and taskset_horizon > 0
        else 0
    )
    satellite_utilization = (
        total_observation_duration / satellite_capacity_time
        if satellite_capacity_time
        else 0.0
    )

    completion_rate = len(completed_task_ids) / total_tasks if total_tasks else 0.0
    weighted_completion_rate = (
        completed_duration / total_duration if total_duration else 0.0
    )
    priority_completion_rate = (
        completed_priority / total_priority if total_priority else 0.0
    )

    return {
        "num_tasks": float(total_tasks),
        "num_completed": float(len(completed_task_ids)),
        "CR": completion_rate,
        "WCR": weighted_completion_rate,
        "priority_score": completed_priority,
        "PCR": priority_completion_rate,
        "TAT": (
            sum(turnaround_times) / len(turnaround_times)
            if turnaround_times
            else 0.0
        ),
        "PC": power_consumption,
        "execution_time_s": 0.0,
        "duplicate_task_count": float(duplicate_task_count),
        "satellite_utilization": satellite_utilization,
    }
