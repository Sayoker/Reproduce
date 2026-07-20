from __future__ import annotations

import dataclasses
from collections import UserList
from typing import Any, TypedDict, cast


class OrbitDict(TypedDict):
    id: int
    eccentricity: float
    semi_major_axis: float
    inclination: float
    right_ascension_of_the_ascending_node: float
    argument_of_perigee: float


OrbitDicts = list[OrbitDict]


@dataclasses.dataclass(frozen=True)
class Orbit:
    id_: int
    eccentricity: float
    semi_major_axis: float
    inclination: float
    right_ascension_of_the_ascending_node: float
    argument_of_perigee: float

    def to_dict(self) -> OrbitDict:
        d = dataclasses.asdict(self)
        d["id"] = d.pop("id_")
        return cast(OrbitDict, d)

    @classmethod
    def from_dict(cls, orbit: OrbitDict) -> "Orbit":
        d = cast(dict[str, Any], orbit.copy())
        d["id_"] = d.pop("id")
        return cls(**d)


class Orbits(UserList[Orbit]):
    def to_dicts(self) -> OrbitDicts:
        return [orbit.to_dict() for orbit in self]
