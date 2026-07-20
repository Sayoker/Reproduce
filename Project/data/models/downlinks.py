from __future__ import annotations

import dataclasses
import json
from collections import UserList
from typing import Any, TypedDict, cast

from .coordinates import Coordinate


class GroundStationDict(TypedDict):
    id: int
    name: str
    coordinate: Coordinate
    downlink_rate: float


@dataclasses.dataclass(frozen=True)
class GroundStation:
    id_: int
    name: str
    coordinate: Coordinate
    downlink_rate: float

    def to_dict(self) -> GroundStationDict:
        d = dataclasses.asdict(self)
        d["id"] = d.pop("id_")
        return cast(GroundStationDict, d)

    @classmethod
    def from_dict(cls, station: GroundStationDict) -> "GroundStation":
        d = cast(dict[str, Any], station.copy())
        d["id_"] = d.pop("id")
        d["coordinate"] = Coordinate(*d["coordinate"])
        return cls(**d)


class DownlinkWindowDict(TypedDict):
    id: int
    satellite_id: int
    ground_station_id: int
    start: int
    end: int
    capacity: float


@dataclasses.dataclass(frozen=True)
class DownlinkWindow:
    id_: int
    satellite_id: int
    ground_station_id: int
    start: int
    end: int
    capacity: float

    def to_dict(self) -> DownlinkWindowDict:
        d = dataclasses.asdict(self)
        d["id"] = d.pop("id_")
        return cast(DownlinkWindowDict, d)

    @classmethod
    def from_dict(cls, window: DownlinkWindowDict) -> "DownlinkWindow":
        d = cast(dict[str, Any], window.copy())
        d["id_"] = d.pop("id")
        return cls(**d)


class DownlinkPlanDict(TypedDict):
    ground_stations: list[GroundStationDict]
    downlink_windows: list[DownlinkWindowDict]


@dataclasses.dataclass(frozen=True)
class DownlinkPlan:
    ground_stations: list[GroundStation]
    downlink_windows: list[DownlinkWindow]

    def to_dict(self) -> DownlinkPlanDict:
        return {
            "ground_stations": [station.to_dict() for station in self.ground_stations],
            "downlink_windows": [window.to_dict() for window in self.downlink_windows],
        }

    @classmethod
    def from_dict(cls, plan: DownlinkPlanDict) -> "DownlinkPlan":
        return cls(
            ground_stations=[
                GroundStation.from_dict(station)
                for station in plan.get("ground_stations", [])
            ],
            downlink_windows=[
                DownlinkWindow.from_dict(window)
                for window in plan.get("downlink_windows", [])
            ],
        )

    @classmethod
    def load(cls, f: Any) -> "DownlinkPlan":
        with open(f, encoding="utf-8") as file:
            return cls.from_dict(json.load(file))

    def dump(self, f: Any) -> None:
        with open(f, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)

    def windows_for_satellite(self, satellite_id: int) -> list[DownlinkWindow]:
        return sorted(
            (
                window
                for window in self.downlink_windows
                if window.satellite_id == satellite_id
            ),
            key=lambda window: (window.start, window.end, window.id_),
        )


class DownlinkWindows(UserList[DownlinkWindow]):
    pass
