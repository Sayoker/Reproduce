from __future__ import annotations

from dataclasses import dataclass

GridId = str


@dataclass(frozen=True)
class GridCell:
    id_: GridId
    level: int
    lat_index: int
    lon_index: int
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
