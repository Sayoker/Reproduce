from __future__ import annotations

import dataclasses
import json
from collections import UserDict
from enum import IntEnum, auto
from typing import Any, TypedDict, cast

from .orbits import Orbit, OrbitDicts, Orbits

Inertia = tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]


class SensorType(IntEnum):
    VISIBLE = auto()
    NEAR_INFRARED = auto()


class SolarPanelDict(TypedDict):
    direction: tuple[float, float, float]
    area: float
    efficiency: float


@dataclasses.dataclass(frozen=True)
class SolarPanel:
    direction: tuple[float, float, float]
    area: float
    efficiency: float

    def to_dict(self) -> SolarPanelDict:
        return cast(SolarPanelDict, dataclasses.asdict(self))


class SensorDict(TypedDict):
    type: SensorType
    enabled: bool
    half_field_of_view: float
    power: float


@dataclasses.dataclass(frozen=True)
class Sensor:
    type_: SensorType
    enabled: bool
    half_field_of_view: float
    power: float

    def to_dict(self) -> SensorDict:
        d = dataclasses.asdict(self)
        d["type"] = d.pop("type_")
        return cast(SensorDict, d)

    @classmethod
    def from_dict(cls, sensor: SensorDict) -> "Sensor":
        d = cast(dict[str, Any], sensor.copy())
        d["type_"] = SensorType(d.pop("type"))
        return cls(**d)


class BatteryDict(TypedDict):
    capacity: float
    percentage: float


@dataclasses.dataclass(frozen=True)
class Battery:
    capacity: float
    percentage: float

    def to_dict(self) -> BatteryDict:
        return cast(BatteryDict, dataclasses.asdict(self))


class ReactionWheelDict(TypedDict):
    rw_type: str
    rw_direction: tuple[float, float, float]
    max_momentum: float
    rw_speed_init: float
    power: float
    efficiency: float


ReactionWheelDicts = tuple[
    ReactionWheelDict,
    ReactionWheelDict,
    ReactionWheelDict,
]


@dataclasses.dataclass(frozen=True)
class ReactionWheel:
    rw_type: str
    rw_direction: tuple[float, float, float]
    max_momentum: float
    rw_speed_init: float
    power: float
    efficiency: float

    def to_dict(self) -> ReactionWheelDict:
        return cast(ReactionWheelDict, dataclasses.asdict(self))


ReactionWheels = tuple[ReactionWheel, ReactionWheel, ReactionWheel]


class MRPControlDict(TypedDict):
    k: float
    ki: float
    p: float
    integral_limit: float


@dataclasses.dataclass(frozen=True)
class MRPControl:
    k: float
    ki: float
    p: float
    integral_limit: float

    def to_dict(self) -> MRPControlDict:
        return cast(MRPControlDict, dataclasses.asdict(self))


class SatelliteDict(TypedDict):
    id: int
    inertia: Inertia
    mass: float
    center_of_mass: tuple[float, float, float]
    orbit: int
    memory_capacity: float
    solar_panel: SolarPanelDict
    sensor: SensorDict
    battery: BatteryDict
    reaction_wheels: ReactionWheelDicts
    mrp_control: MRPControlDict
    true_anomaly: float
    mrp_attitude_bn: tuple[float, float, float]


SatelliteDicts = list[SatelliteDict]


@dataclasses.dataclass(frozen=True)
class Satellite:
    id_: int
    inertia: Inertia
    mass: float
    center_of_mass: tuple[float, float, float]
    orbit_id: int
    orbit: Orbit
    memory_capacity: float
    solar_panel: SolarPanel
    sensor: Sensor
    battery: Battery
    reaction_wheels: ReactionWheels
    mrp_control: MRPControl
    true_anomaly: float
    mrp_attitude_bn: tuple[float, float, float]

    def to_dict(self) -> SatelliteDict:
        d = dataclasses.asdict(self)
        d["id"] = d.pop("id_")
        d["orbit"] = d.pop("orbit_id")
        d.pop("orbit")
        d["solar_panel"] = self.solar_panel.to_dict()
        d["sensor"] = self.sensor.to_dict()
        d["battery"] = self.battery.to_dict()
        d["reaction_wheels"] = tuple(
            reaction_wheel.to_dict() for reaction_wheel in self.reaction_wheels
        )
        d["mrp_control"] = self.mrp_control.to_dict()
        return cast(SatelliteDict, d)

    @classmethod
    def from_dict(
        cls,
        satellite: SatelliteDict,
        orbits: dict[int, Orbit],
    ) -> "Satellite":
        d = cast(dict[str, Any], satellite.copy())
        d["id_"] = d.pop("id")
        d["orbit_id"] = d["orbit"]
        d["orbit"] = orbits[d["orbit"]]
        d.setdefault("memory_capacity", 0.0)
        d["solar_panel"] = SolarPanel(**d["solar_panel"])
        d["sensor"] = Sensor.from_dict(d["sensor"])
        d["battery"] = Battery(**d["battery"])
        d["reaction_wheels"] = tuple(
            ReactionWheel(**reaction_wheel)
            for reaction_wheel in d.pop("reaction_wheels")
        )
        d["mrp_control"] = MRPControl(**d.pop("mrp_control"))
        return cls(**d)


Satellites = list[Satellite]


class ConstellationDict(TypedDict):
    orbits: OrbitDicts
    satellites: SatelliteDicts


class Constellation(UserDict[int, Satellite]):
    @property
    def orbits(self) -> Orbits:
        orbit_dict = {
            satellite.orbit_id: satellite.orbit
            for satellite in self.values()
        }
        return Orbits(
            sorted(
                orbit_dict.values(),
                key=lambda orbit: orbit.id_,
            ),
        )

    def sort(self) -> Satellites:
        return sorted(
            self.values(),
            key=lambda satellite: satellite.id_,
        )

    def to_dict(self) -> ConstellationDict:
        return ConstellationDict(
            orbits=self.orbits.to_dicts(),
            satellites=[satellite.to_dict() for satellite in self.sort()],
        )

    @classmethod
    def from_dict(cls, constellation: ConstellationDict) -> "Constellation":
        orbits = {
            orbit["id"]: Orbit.from_dict(orbit)
            for orbit in constellation["orbits"]
        }
        satellites = {
            satellite["id"]: Satellite.from_dict(satellite, orbits)
            for satellite in constellation["satellites"]
        }
        return cls(satellites)

    def dump(self, f: Any) -> None:
        with open(f, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)

    @classmethod
    def load(cls, f: Any) -> "Constellation":
        with open(f, encoding="utf-8") as file:
            return cls.from_dict(json.load(file))
