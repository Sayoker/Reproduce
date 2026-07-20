from __future__ import annotations

import math

import numpy as np
from Basilisk.utilities import macros, orbitalMotion

from config import AttitudeConfig
from ..models.constants import MU_EARTH
from ..models.constellations import Satellite
from ..models.tasksets import Task
from .orbit_state import OrbitStateProvider

EARTH_ROTATION_RATE_RAD_S = 7.2921159e-5


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def angle_between_rad(a: np.ndarray, b: np.ndarray) -> float:
    a_u = _unit(a)
    b_u = _unit(b)
    cosine = float(np.clip(np.dot(a_u, b_u), -1.0, 1.0))
    return math.acos(cosine)


def ecef_to_eci(vector_ecef: np.ndarray, time_s: float) -> np.ndarray:
    theta = EARTH_ROTATION_RATE_RAD_S * time_s
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rotation = np.array(
        [
            [cos_t, -sin_t, 0.0],
            [sin_t, cos_t, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )
    return vector_ecef @ rotation


def task_position_eci(task: Task, time_s: float) -> np.ndarray:
    return ecef_to_eci(np.array(task.coordinate_ecef, dtype=float), time_s)


def satellite_position_eci(satellite: Satellite, time_s: float) -> np.ndarray:
    elements = orbitalMotion.ClassicElements()
    orbit = satellite.orbit
    elements.e = orbit.eccentricity
    elements.a = orbit.semi_major_axis
    elements.i = orbit.inclination * macros.D2R
    elements.Omega = orbit.right_ascension_of_the_ascending_node * macros.D2R
    elements.omega = orbit.argument_of_perigee * macros.D2R

    mean_motion = math.sqrt(MU_EARTH / (orbit.semi_major_axis**3))
    elements.f = (satellite.true_anomaly * macros.D2R + mean_motion * time_s) % (
        2 * math.pi
    )
    position, _ = orbitalMotion.elem2rv(MU_EARTH, elements)
    return np.array(position, dtype=float)


def line_of_sight_vector(
    satellite: Satellite,
    task: Task,
    time_s: float,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> np.ndarray:
    sat_pos, task_pos = _satellite_and_task_positions(
        satellite,
        task,
        time_s,
        orbit_state_provider,
    )
    return task_pos - sat_pos


def off_nadir_angle_rad(
    satellite: Satellite,
    task: Task,
    time_s: float,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> float:
    sat_pos, task_pos = _satellite_and_task_positions(
        satellite,
        task,
        time_s,
        orbit_state_provider,
    )
    los = task_pos - sat_pos
    nadir = -sat_pos
    return angle_between_rad(los, nadir)


def above_horizon(
    satellite: Satellite,
    task: Task,
    time_s: float,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> bool:
    sat_pos, task_pos = _satellite_and_task_positions(
        satellite,
        task,
        time_s,
        orbit_state_provider,
    )
    task_to_sat = sat_pos - task_pos
    local_zenith = task_pos
    return float(np.dot(task_to_sat, local_zenith)) > 0.0


def is_observable(
    satellite: Satellite,
    task: Task,
    time_s: float,
    attitude: AttitudeConfig,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> tuple[bool, float]:
    angle = off_nadir_angle_rad(satellite, task, time_s, orbit_state_provider)
    max_angle = math.radians(attitude.max_off_nadir_deg)
    observable = (
        above_horizon(satellite, task, time_s, orbit_state_provider)
        and angle <= max_angle
    )
    return observable, math.degrees(angle)


def _satellite_and_task_positions(
    satellite: Satellite,
    task: Task,
    time_s: float,
    orbit_state_provider: OrbitStateProvider | None,
) -> tuple[np.ndarray, np.ndarray]:
    if orbit_state_provider is None:
        return satellite_position_eci(satellite, time_s), task_position_eci(task, time_s)
    state = orbit_state_provider.state_at(satellite, time_s)
    task_ecef = orbit_state_provider.geodetic_to_earth_fixed(
        float(task.coordinate.x),
        float(task.coordinate.y),
        0.0,
    )
    task_pos = orbit_state_provider.earth_fixed_to_inertial(
        task_ecef,
        time_s,
    )
    return np.asarray(state.position_inertial_m, dtype=float), np.asarray(task_pos, dtype=float)


def transition_time_s(
    previous_los: np.ndarray | None,
    satellite: Satellite,
    task: Task,
    time_s: float,
    attitude: AttitudeConfig,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> float:
    if previous_los is None:
        if not attitude.initial_slew_from_nadir:
            return 0.0
        if orbit_state_provider is None:
            sat_pos = satellite_position_eci(satellite, time_s)
        else:
            sat_pos = np.asarray(
                orbit_state_provider.state_at(satellite, time_s).position_inertial_m,
                dtype=float,
            )
        current_direction = -sat_pos
    else:
        current_direction = previous_los

    target_direction = line_of_sight_vector(
        satellite,
        task,
        time_s,
        orbit_state_provider,
    )
    slew_angle_deg = math.degrees(angle_between_rad(current_direction, target_direction))
    return slew_angle_deg / attitude.max_slew_rate_deg_s + attitude.settling_time_s
