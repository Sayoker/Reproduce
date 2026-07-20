from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from ..models.constellations import Satellite


@dataclass(frozen=True)
class OrbitStateSample:
    inertial_frame: str
    position_inertial_m: np.ndarray
    velocity_inertial_mps: np.ndarray
    position_ecef_m: np.ndarray
    subpoint_latitude_deg: float
    subpoint_longitude_deg: float
    altitude_m: float
    source: str


class OrbitStateProvider(Protocol):
    @property
    def cache_fingerprint(self) -> str: ...

    def state_at(self, satellite: Satellite, time_s: float) -> OrbitStateSample: ...

    def prepare_states(
        self,
        requests: Sequence[tuple[Satellite, Sequence[float]]],
    ) -> None:
        ...

    def earth_fixed_to_inertial(
        self,
        vector_ecef_m: np.ndarray,
        time_s: float,
    ) -> np.ndarray: ...

    def geodetic_to_earth_fixed(
        self,
        latitude_deg: float,
        longitude_deg: float,
        altitude_m: float = 0.0,
    ) -> np.ndarray: ...
