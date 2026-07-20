from __future__ import annotations

import dataclasses
import json
import math
from collections import UserList
from functools import cached_property
from typing import Any, TypedDict, cast

from .constellations import SensorType
from .constants import ECCENTRICITY_EARTH, RADIUS_EARTH
from .coordinates import Coordinate, CoordinateECEF


class TaskDict(TypedDict):
    id: int
    release_time: int
    due_time: int
    duration: int
    coordinate: Coordinate
    sensor_type: SensorType
    memory_required: float
    priority: float


TaskDicts = list[TaskDict]


@dataclasses.dataclass(frozen=True)
class Task:
    id_: int
    release_time: int
    due_time: int
    duration: int
    coordinate: Coordinate
    sensor_type: SensorType
    memory_required: float = 0.0
    priority: float = 1.0

    @cached_property
    def coordinate_ecef(self) -> CoordinateECEF:
        latitude = math.radians(self.coordinate.x)
        longitude = math.radians(self.coordinate.y)
        altitude = 0.0

        n = RADIUS_EARTH / math.sqrt(
            1.0 - ECCENTRICITY_EARTH * math.sin(latitude) ** 2,
        )

        return CoordinateECEF(
            (n + altitude) * math.cos(latitude) * math.cos(longitude),
            (n + altitude) * math.cos(latitude) * math.sin(longitude),
            ((1.0 - ECCENTRICITY_EARTH) * n + altitude) * math.sin(latitude),
        )

    def to_dict(self) -> TaskDict:
        d = dataclasses.asdict(self)
        d["id"] = d.pop("id_")
        return cast(TaskDict, d)

    @classmethod
    def from_dict(cls, task: TaskDict) -> "Task":
        d = cast(dict[str, Any], task.copy())
        d["id_"] = d.pop("id")
        d["coordinate"] = Coordinate(*d["coordinate"])
        d["sensor_type"] = SensorType(d["sensor_type"])
        d.setdefault("memory_required", 0.0)
        d.setdefault("priority", 1.0)
        return cls(**d)


class TaskSet(UserList[Task]):
    def to_dicts(self) -> TaskDicts:
        return [task.to_dict() for task in self]

    @classmethod
    def from_dicts(cls, tasks: TaskDicts) -> "TaskSet":
        return cls(map(Task.from_dict, tasks))

    def dump(self, f: Any) -> None:
        with open(f, "w", encoding="utf-8") as file:
            json.dump(self.to_dicts(), file, indent=2)

    @classmethod
    def load(cls, f: Any) -> "TaskSet":
        with open(f, encoding="utf-8") as file:
            return cls.from_dicts(json.load(file))
