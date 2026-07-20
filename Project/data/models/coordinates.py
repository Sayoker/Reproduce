from __future__ import annotations

from typing import NamedTuple


class Coordinate(NamedTuple):
    x: float  # latitude, degrees
    y: float  # longitude, degrees


class CoordinateECEF(NamedTuple):
    x: float
    y: float
    z: float
