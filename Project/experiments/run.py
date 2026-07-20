from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms import SCHEDULERS
from config import (
    AlgorithmConfig,
    AlnsConfig,
    AttitudeConfig,
    EagiConfig,
    EheDcfConfig,
    FulfillmentConfig,
    GndNssConfig,
    IalnsTsfConfig,
    ResourceConfig,
    RunConfig,
    SchedulerConfig,
    SfmodboConfig,
)
from controller import Controller, ExperimentPaths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a reproducible scheduler experiment from a YAML config.",
    )
    parser.add_argument("config", help="Path to one experiment YAML file.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and validate the experiment config without running schedulers.",
    )
    parser.add_argument(
        "--test-run",
        action="store_true",
        help="Write outputs under outputs/<date>/test/ instead of allocating a numbered formal run directory.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError(f"config file does not exist: {path}")
    with path.open(encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"experiment config must be a mapping: {path}")
    return payload


def validate_keys(
    payload: dict[str, Any],
    *,
    allowed: set[str],
    path: str,
) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        keys = ", ".join(unknown)
        allowed_keys = ", ".join(sorted(allowed))
        raise ValueError(f"unknown field(s) at {path}: {keys}. Allowed: {allowed_keys}")


def require_mapping(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"missing or invalid mapping: {key}")
    return value


def require_string(payload: dict[str, Any], key: str, *, path: str | None = None) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"missing or invalid string: {path or key}")
    return value


def optional_string(payload: dict[str, Any], key: str, *, path: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path} must be a non-empty string when provided")
    return value


def optional_int(
    payload: dict[str, Any],
    key: str,
    *,
    path: str,
    default: int,
    minimum: int | None = None,
) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{path} must be >= {minimum}")
    return value


def optional_float(
    payload: dict[str, Any],
    key: str,
    *,
    path: str,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a number")
    result = float(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{path} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{path} must be <= {maximum}")
    return result


def optional_bool(
    payload: dict[str, Any],
    key: str,
    *,
    path: str,
    default: bool,
) -> bool:
    value = payload.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be true or false")
    return value


def existing_input_path(value: str, *, path: str) -> None:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    if not candidate.exists():
        raise ValueError(f"{path} does not exist: {value}")


def parse_algorithms(run_config: dict[str, Any]) -> list[str]:
    algorithms = run_config.get("algorithms")
    if not isinstance(algorithms, list) or not algorithms:
        raise ValueError("run.algorithms must be a non-empty list")
    names = []
    for algorithm in algorithms:
        if not isinstance(algorithm, str):
            raise ValueError("run.algorithms entries must be strings")
        if algorithm not in SCHEDULERS:
            choices = ", ".join(sorted(SCHEDULERS))
            raise ValueError(f"unknown algorithm '{algorithm}'. Choices: {choices}")
        if algorithm in names:
            raise ValueError(f"duplicate algorithm in run.algorithms: {algorithm}")
        names.append(algorithm)
    return names


def validate_payload(payload: dict[str, Any]) -> None:
    validate_keys(
        payload,
        allowed={"name", "inputs", "run", "attitude", "resources", "fulfillments", "gnd_nss", "eagi", "alns", "ialns_tsf", "ehe_dcf", "sfmodbo"},
        path="root",
    )
    require_string(payload, "name", path="name")

    inputs = require_mapping(payload, "inputs")
    validate_keys(inputs, allowed={"constellation", "taskset", "downlink"}, path="inputs")
    existing_input_path(
        require_string(inputs, "constellation", path="inputs.constellation"),
        path="inputs.constellation",
    )
    existing_input_path(
        require_string(inputs, "taskset", path="inputs.taskset"),
        path="inputs.taskset",
    )
    downlink = optional_string(inputs, "downlink", path="inputs.downlink")
    if downlink is not None:
        existing_input_path(downlink, path="inputs.downlink")

    run = require_mapping(payload, "run")
    validate_keys(
        run,
        allowed={"algorithms", "output", "horizon_s", "scan_step_s"},
        path="run",
    )
    parse_algorithms(run)
    require_string(run, "output", path="run.output")
    optional_int(run, "horizon_s", path="run.horizon_s", default=3600, minimum=1)
    optional_int(run, "scan_step_s", path="run.scan_step_s", default=10, minimum=1)

    attitude = payload.get("attitude", {})
    if not isinstance(attitude, dict):
        raise ValueError("attitude must be a mapping when provided")
    validate_keys(
        attitude,
        allowed={
            "max_off_nadir_deg",
            "max_slew_rate_deg_s",
            "settling_time_s",
            "initial_slew_from_nadir",
        },
        path="attitude",
    )
    optional_float(
        attitude,
        "max_off_nadir_deg",
        path="attitude.max_off_nadir_deg",
        default=60.0,
        minimum=0.0,
        maximum=90.0,
    )
    optional_float(
        attitude,
        "max_slew_rate_deg_s",
        path="attitude.max_slew_rate_deg_s",
        default=1.0,
        minimum=0.0,
    )
    optional_float(
        attitude,
        "settling_time_s",
        path="attitude.settling_time_s",
        default=0.0,
        minimum=0.0,
    )
    optional_bool(
        attitude,
        "initial_slew_from_nadir",
        path="attitude.initial_slew_from_nadir",
        default=False,
    )

    resources = payload.get("resources", {})
    if not isinstance(resources, dict):
        raise ValueError("resources must be a mapping when provided")
    validate_keys(
        resources,
        allowed={"memory_capacity_per_satellite"},
        path="resources",
    )
    memory_capacity_per_satellite = resources.get("memory_capacity_per_satellite")
    if memory_capacity_per_satellite is not None:
        optional_float(
            resources,
            "memory_capacity_per_satellite",
            path="resources.memory_capacity_per_satellite",
            default=0.0,
            minimum=0.0,
        )

    fulfillments = payload.get("fulfillments", {})
    if not isinstance(fulfillments, dict):
        raise ValueError("fulfillments must be a mapping when provided")
    validate_keys(
        fulfillments,
        allowed={"max_per_pair", "limit_per_pair"},
        path="fulfillments",
    )
    optional_int(
        fulfillments,
        "max_per_pair",
        path="fulfillments.max_per_pair",
        default=3,
        minimum=1,
    )
    optional_bool(
        fulfillments,
        "limit_per_pair",
        path="fulfillments.limit_per_pair",
        default=True,
    )

    gnd_nss = payload.get("gnd_nss", {})
    if not isinstance(gnd_nss, dict):
        raise ValueError("gnd_nss must be a mapping when provided")
    validate_keys(
        gnd_nss,
        allowed={
            "rho",
            "iterations",
            "unassign_probability",
            "seed",
            "initial_solution",
            "max_fulfillments_per_pair",
        },
        path="gnd_nss",
    )
    optional_int(gnd_nss, "rho", path="gnd_nss.rho", default=5, minimum=1)
    optional_int(
        gnd_nss,
        "iterations",
        path="gnd_nss.iterations",
        default=20,
        minimum=0,
    )
    optional_float(
        gnd_nss,
        "unassign_probability",
        path="gnd_nss.unassign_probability",
        default=0.7,
        minimum=0.0,
        maximum=1.0,
    )
    optional_int(gnd_nss, "seed", path="gnd_nss.seed", default=0)
    optional_string(gnd_nss, "initial_solution", path="gnd_nss.initial_solution")
    optional_int(
        gnd_nss,
        "max_fulfillments_per_pair",
        path="gnd_nss.max_fulfillments_per_pair",
        default=3,
        minimum=1,
    )


    alns = payload.get("alns", {})
    if not isinstance(alns, dict):
        raise ValueError("alns must be a mapping when provided")
    validate_keys(
        alns,
        allowed={
            "iterations",
            "removal_fraction",
            "segment_size",
            "reaction_factor",
            "annealing_coefficient",
            "seed",
        },
        path="alns",
    )
    optional_int(alns, "iterations", path="alns.iterations", default=500, minimum=0)
    optional_float(
        alns,
        "removal_fraction",
        path="alns.removal_fraction",
        default=0.1,
        minimum=0.0,
        maximum=1.0,
    )
    optional_int(alns, "segment_size", path="alns.segment_size", default=50, minimum=1)
    optional_float(
        alns,
        "reaction_factor",
        path="alns.reaction_factor",
        default=0.5,
        minimum=0.0,
        maximum=1.0,
    )
    optional_float(
        alns,
        "annealing_coefficient",
        path="alns.annealing_coefficient",
        default=0.9975,
        minimum=0.0,
        maximum=1.0,
    )
    optional_int(alns, "seed", path="alns.seed", default=0)

    ialns_tsf = payload.get("ialns_tsf", {})
    if not isinstance(ialns_tsf, dict):
        raise ValueError("ialns_tsf must be a mapping when provided")
    validate_keys(
        ialns_tsf,
        allowed={
            "iterations",
            "removal_fraction",
            "operator_update_interval",
            "reaction_factor",
            "temperature_initial",
            "temperature_min",
            "annealing_coefficient",
            "roulette_exponent",
            "tabu_length",
            "tabu_decrement",
            "feedback_penalty",
            "reallocation_patience",
            "conflict_weight_time",
            "conflict_weight_load",
            "conflict_weight_attitude",
            "seed",
            "resource_level",
        },
        path="ialns_tsf",
    )
    optional_int(ialns_tsf, "iterations", path="ialns_tsf.iterations", default=1000, minimum=0)
    optional_float(
        ialns_tsf,
        "removal_fraction",
        path="ialns_tsf.removal_fraction",
        default=0.1,
        minimum=0.0,
        maximum=1.0,
    )
    optional_int(
        ialns_tsf,
        "operator_update_interval",
        path="ialns_tsf.operator_update_interval",
        default=50,
        minimum=1,
    )
    optional_float(
        ialns_tsf,
        "reaction_factor",
        path="ialns_tsf.reaction_factor",
        default=0.5,
        minimum=0.0,
        maximum=1.0,
    )
    temperature_initial = ialns_tsf.get("temperature_initial")
    if temperature_initial is not None:
        if isinstance(temperature_initial, bool) or not isinstance(temperature_initial, (int, float)):
            raise ValueError("ialns_tsf.temperature_initial must be a number or null")
        if float(temperature_initial) <= 0:
            raise ValueError("ialns_tsf.temperature_initial must be > 0")
    optional_float(
        ialns_tsf,
        "temperature_min",
        path="ialns_tsf.temperature_min",
        default=1e-3,
        minimum=0.0,
    )
    optional_float(
        ialns_tsf,
        "annealing_coefficient",
        path="ialns_tsf.annealing_coefficient",
        default=0.9975,
        minimum=0.0,
        maximum=1.0,
    )
    optional_int(ialns_tsf, "roulette_exponent", path="ialns_tsf.roulette_exponent", default=2, minimum=1)
    optional_int(ialns_tsf, "tabu_length", path="ialns_tsf.tabu_length", default=9, minimum=0)
    optional_int(ialns_tsf, "tabu_decrement", path="ialns_tsf.tabu_decrement", default=1, minimum=1)
    optional_float(
        ialns_tsf,
        "feedback_penalty",
        path="ialns_tsf.feedback_penalty",
        default=1.0,
        minimum=0.0,
    )
    optional_int(
        ialns_tsf,
        "reallocation_patience",
        path="ialns_tsf.reallocation_patience",
        default=50,
        minimum=1,
    )
    optional_float(
        ialns_tsf,
        "conflict_weight_time",
        path="ialns_tsf.conflict_weight_time",
        default=1.0,
        minimum=0.0,
    )
    optional_float(
        ialns_tsf,
        "conflict_weight_load",
        path="ialns_tsf.conflict_weight_load",
        default=1.0,
        minimum=0.0,
    )
    optional_float(
        ialns_tsf,
        "conflict_weight_attitude",
        path="ialns_tsf.conflict_weight_attitude",
        default=1.0,
        minimum=0.0,
    )
    optional_int(ialns_tsf, "seed", path="ialns_tsf.seed", default=0)
    resource_level = optional_string(ialns_tsf, "resource_level", path="ialns_tsf.resource_level") or "satellite"
    if resource_level not in ("satellite",):
        raise ValueError("ialns_tsf.resource_level currently supports only 'satellite'")

    ehe_dcf = payload.get("ehe_dcf", {})
    if not isinstance(ehe_dcf, dict):
        raise ValueError("ehe_dcf must be a mapping when provided")
    validate_keys(
        ehe_dcf,
        allowed={
            "iterations",
            "alpha",
            "beta",
            "rho",
            "pheromone_dilution",
            "tabu_length",
            "tabu_decrement",
            "priority_decay",
            "status_weight_load",
            "status_weight_conflict",
            "resource_level",
            "pseudo_orbit_period_s",
            "max_exact_tasks_per_resource",
            "lower_solver",
            "seed",
        },
        path="ehe_dcf",
    )
    optional_int(ehe_dcf, "iterations", path="ehe_dcf.iterations", default=50, minimum=0)
    optional_float(ehe_dcf, "alpha", path="ehe_dcf.alpha", default=1.0, minimum=0.0)
    optional_float(ehe_dcf, "beta", path="ehe_dcf.beta", default=1.0, minimum=0.0)
    optional_float(ehe_dcf, "rho", path="ehe_dcf.rho", default=0.1, minimum=0.0, maximum=1.0)
    optional_float(
        ehe_dcf,
        "pheromone_dilution",
        path="ehe_dcf.pheromone_dilution",
        default=1.0,
        minimum=0.0,
    )
    optional_int(ehe_dcf, "tabu_length", path="ehe_dcf.tabu_length", default=5, minimum=0)
    optional_int(ehe_dcf, "tabu_decrement", path="ehe_dcf.tabu_decrement", default=1, minimum=1)
    optional_float(
        ehe_dcf,
        "priority_decay",
        path="ehe_dcf.priority_decay",
        default=1.0,
        minimum=0.0,
    )
    optional_float(
        ehe_dcf,
        "status_weight_load",
        path="ehe_dcf.status_weight_load",
        default=1.0,
        minimum=0.0,
    )
    optional_float(
        ehe_dcf,
        "status_weight_conflict",
        path="ehe_dcf.status_weight_conflict",
        default=1.0,
        minimum=0.0,
    )
    ehe_resource_level = optional_string(ehe_dcf, "resource_level", path="ehe_dcf.resource_level") or "pseudo_orbit"
    if ehe_resource_level not in ("pseudo_orbit", "satellite"):
        raise ValueError("ehe_dcf.resource_level must be 'pseudo_orbit' or 'satellite'")
    optional_int(
        ehe_dcf,
        "pseudo_orbit_period_s",
        path="ehe_dcf.pseudo_orbit_period_s",
        default=5400,
        minimum=1,
    )
    optional_int(
        ehe_dcf,
        "max_exact_tasks_per_resource",
        path="ehe_dcf.max_exact_tasks_per_resource",
        default=12,
        minimum=1,
    )
    ehe_lower_solver = optional_string(ehe_dcf, "lower_solver", path="ehe_dcf.lower_solver") or "branch_and_bound"
    if ehe_lower_solver not in ("branch_and_bound",):
        raise ValueError("ehe_dcf.lower_solver currently supports only 'branch_and_bound'")
    optional_int(ehe_dcf, "seed", path="ehe_dcf.seed", default=0)

    sfmodbo = payload.get("sfmodbo", {})
    if not isinstance(sfmodbo, dict):
        raise ValueError("sfmodbo must be a mapping when provided")
    validate_keys(
        sfmodbo,
        allowed={
            "iterations",
            "population_size",
            "archive_size",
            "seed",
            "resource_level",
            "imaging_energy_rate",
            "slew_energy_rate",
            "profit_weight",
            "energy_weight",
            "load_weight",
            "w_min",
            "w_max",
            "attenuation_alpha",
            "cauchy_scale",
            "theft_step_scale",
        },
        path="sfmodbo",
    )
    optional_int(sfmodbo, "iterations", path="sfmodbo.iterations", default=300, minimum=1)
    optional_int(sfmodbo, "population_size", path="sfmodbo.population_size", default=80, minimum=4)
    optional_int(sfmodbo, "archive_size", path="sfmodbo.archive_size", default=100, minimum=1)
    sf_resource_level = optional_string(sfmodbo, "resource_level", path="sfmodbo.resource_level") or "satellite"
    if sf_resource_level not in ("satellite",):
        raise ValueError("sfmodbo.resource_level currently supports only 'satellite'")
    optional_float(sfmodbo, "imaging_energy_rate", path="sfmodbo.imaging_energy_rate", default=1.0, minimum=0.0)
    optional_float(sfmodbo, "slew_energy_rate", path="sfmodbo.slew_energy_rate", default=0.1, minimum=0.0)
    optional_float(sfmodbo, "profit_weight", path="sfmodbo.profit_weight", default=1.0, minimum=0.0)
    optional_float(sfmodbo, "energy_weight", path="sfmodbo.energy_weight", default=1.0, minimum=0.0)
    optional_float(sfmodbo, "load_weight", path="sfmodbo.load_weight", default=1.0, minimum=0.0)
    optional_float(sfmodbo, "w_min", path="sfmodbo.w_min", default=0.2, minimum=0.0, maximum=1.0)
    optional_float(sfmodbo, "w_max", path="sfmodbo.w_max", default=0.9, minimum=0.0, maximum=1.0)
    optional_float(sfmodbo, "attenuation_alpha", path="sfmodbo.attenuation_alpha", default=3.0, minimum=0.0)
    optional_float(sfmodbo, "cauchy_scale", path="sfmodbo.cauchy_scale", default=0.1, minimum=0.0)
    optional_float(sfmodbo, "theft_step_scale", path="sfmodbo.theft_step_scale", default=0.1, minimum=0.0)
    optional_int(sfmodbo, "seed", path="sfmodbo.seed", default=0)

    eagi = payload.get("eagi", {})
    if not isinstance(eagi, dict):
        raise ValueError("eagi must be a mapping when provided")
    validate_keys(
        eagi,
        allowed={
            "backend",
            "resolution_deg",
            "h3_resolution",
            "h3_coverage_ring_extra",
            "task_neighbor_radius",
            "planning_neighbor_radius",
            "candidate_refinement_step_s",
            "candidate_refinement_window_s",
        },
        path="eagi",
    )
    backend = optional_string(eagi, "backend", path="eagi.backend") or "simple"
    if backend not in ("simple", "h3"):
        raise ValueError("eagi.backend currently supports only 'simple' and 'h3'")
    optional_float(
        eagi,
        "resolution_deg",
        path="eagi.resolution_deg",
        default=1.0,
        minimum=0.000001,
        maximum=180.0,
    )
    optional_int(
        eagi,
        "h3_resolution",
        path="eagi.h3_resolution",
        default=2,
        minimum=0,
    )
    optional_int(
        eagi,
        "h3_coverage_ring_extra",
        path="eagi.h3_coverage_ring_extra",
        default=1,
        minimum=0,
    )
    optional_int(
        eagi,
        "task_neighbor_radius",
        path="eagi.task_neighbor_radius",
        default=0,
        minimum=0,
    )
    optional_int(
        eagi,
        "planning_neighbor_radius",
        path="eagi.planning_neighbor_radius",
        default=1,
        minimum=0,
    )
    optional_int(
        eagi,
        "candidate_refinement_step_s",
        path="eagi.candidate_refinement_step_s",
        default=0,
        minimum=0,
    )
    optional_int(
        eagi,
        "candidate_refinement_window_s",
        path="eagi.candidate_refinement_window_s",
        default=0,
        minimum=0,
    )


def build_scheduler_config(payload: dict[str, Any]) -> SchedulerConfig:
    inputs = require_mapping(payload, "inputs")
    run = require_mapping(payload, "run")
    attitude = payload.get("attitude", {})
    gnd_nss = payload.get("gnd_nss", {})
    eagi = payload.get("eagi", {})
    alns = payload.get("alns", {})
    ialns_tsf = payload.get("ialns_tsf", {})
    ehe_dcf = payload.get("ehe_dcf", {})
    sfmodbo = payload.get("sfmodbo", {})
    fulfillments = payload.get("fulfillments", {})
    max_per_pair = optional_int(
        fulfillments,
        "max_per_pair",
        path="fulfillments.max_per_pair",
        default=optional_int(
            gnd_nss,
            "max_fulfillments_per_pair",
            path="gnd_nss.max_fulfillments_per_pair",
            default=3,
            minimum=1,
        ),
        minimum=1,
    )

    return SchedulerConfig(
        run=RunConfig(
            scan_step_s=optional_int(
                run,
                "scan_step_s",
                path="run.scan_step_s",
                default=10,
                minimum=1,
            ),
            horizon_s=optional_int(
                run,
                "horizon_s",
                path="run.horizon_s",
                default=3600,
                minimum=1,
            ),
        ),
        attitude=AttitudeConfig(
            max_off_nadir_deg=optional_float(
                attitude,
                "max_off_nadir_deg",
                path="attitude.max_off_nadir_deg",
                default=60.0,
                minimum=0.0,
                maximum=90.0,
            ),
            max_slew_rate_deg_s=optional_float(
                attitude,
                "max_slew_rate_deg_s",
                path="attitude.max_slew_rate_deg_s",
                default=1.0,
                minimum=0.0,
            ),
            settling_time_s=optional_float(
                attitude,
                "settling_time_s",
                path="attitude.settling_time_s",
                default=0.0,
                minimum=0.0,
            ),
            initial_slew_from_nadir=optional_bool(
                attitude,
                "initial_slew_from_nadir",
                path="attitude.initial_slew_from_nadir",
                default=False,
            ),
        ),
        resources=ResourceConfig(
            downlink_path=optional_string(inputs, "downlink", path="inputs.downlink"),
            memory_capacity_per_satellite=(
                optional_float(
                    payload.get("resources", {}),
                    "memory_capacity_per_satellite",
                    path="resources.memory_capacity_per_satellite",
                    default=0.0,
                    minimum=0.0,
                )
                if payload.get("resources", {}).get("memory_capacity_per_satellite")
                is not None
                else None
            ),
        ),
        fulfillments=FulfillmentConfig(
            max_per_pair=max_per_pair,
            limit_per_pair=optional_bool(
                fulfillments,
                "limit_per_pair",
                path="fulfillments.limit_per_pair",
                default=True,
            ),
        ),
        algorithms=AlgorithmConfig(
            gnd_nss=GndNssConfig(
                rho=optional_int(gnd_nss, "rho", path="gnd_nss.rho", default=5, minimum=1),
                iterations=optional_int(
                    gnd_nss,
                    "iterations",
                    path="gnd_nss.iterations",
                    default=20,
                    minimum=0,
                ),
                unassign_probability=optional_float(
                    gnd_nss,
                    "unassign_probability",
                    path="gnd_nss.unassign_probability",
                    default=0.7,
                    minimum=0.0,
                    maximum=1.0,
                ),
                seed=optional_int(gnd_nss, "seed", path="gnd_nss.seed", default=0),
                initial_solution=optional_string(
                    gnd_nss,
                    "initial_solution",
                    path="gnd_nss.initial_solution",
                )
                or "decomposition",
            ),
            eagi=EagiConfig(
                backend=optional_string(eagi, "backend", path="eagi.backend") or "simple",
                resolution_deg=optional_float(
                    eagi,
                    "resolution_deg",
                    path="eagi.resolution_deg",
                    default=1.0,
                    minimum=0.000001,
                    maximum=180.0,
                ),
                h3_resolution=optional_int(
                    eagi,
                    "h3_resolution",
                    path="eagi.h3_resolution",
                    default=2,
                    minimum=0,
                ),
                h3_coverage_ring_extra=optional_int(
                    eagi,
                    "h3_coverage_ring_extra",
                    path="eagi.h3_coverage_ring_extra",
                    default=1,
                    minimum=0,
                ),
                task_neighbor_radius=optional_int(
                    eagi,
                    "task_neighbor_radius",
                    path="eagi.task_neighbor_radius",
                    default=0,
                    minimum=0,
                ),
                planning_neighbor_radius=optional_int(
                    eagi,
                    "planning_neighbor_radius",
                    path="eagi.planning_neighbor_radius",
                    default=1,
                    minimum=0,
                ),
                candidate_refinement_step_s=optional_int(
                    eagi,
                    "candidate_refinement_step_s",
                    path="eagi.candidate_refinement_step_s",
                    default=0,
                    minimum=0,
                ),
                candidate_refinement_window_s=optional_int(
                    eagi,
                    "candidate_refinement_window_s",
                    path="eagi.candidate_refinement_window_s",
                    default=0,
                    minimum=0,
                ),
            ),
            alns=AlnsConfig(
                iterations=optional_int(
                    alns, "iterations", path="alns.iterations", default=500, minimum=0
                ),
                removal_fraction=optional_float(
                    alns,
                    "removal_fraction",
                    path="alns.removal_fraction",
                    default=0.1,
                    minimum=0.0,
                    maximum=1.0,
                ),
                segment_size=optional_int(
                    alns, "segment_size", path="alns.segment_size", default=50, minimum=1
                ),
                reaction_factor=optional_float(
                    alns,
                    "reaction_factor",
                    path="alns.reaction_factor",
                    default=0.5,
                    minimum=0.0,
                    maximum=1.0,
                ),
                annealing_coefficient=optional_float(
                    alns,
                    "annealing_coefficient",
                    path="alns.annealing_coefficient",
                    default=0.9975,
                    minimum=0.0,
                    maximum=1.0,
                ),
                seed=optional_int(alns, "seed", path="alns.seed", default=0),
            ),
            ialns_tsf=IalnsTsfConfig(
                iterations=optional_int(
                    ialns_tsf, "iterations", path="ialns_tsf.iterations", default=1000, minimum=0
                ),
                removal_fraction=optional_float(
                    ialns_tsf,
                    "removal_fraction",
                    path="ialns_tsf.removal_fraction",
                    default=0.1,
                    minimum=0.0,
                    maximum=1.0,
                ),
                operator_update_interval=optional_int(
                    ialns_tsf,
                    "operator_update_interval",
                    path="ialns_tsf.operator_update_interval",
                    default=50,
                    minimum=1,
                ),
                reaction_factor=optional_float(
                    ialns_tsf,
                    "reaction_factor",
                    path="ialns_tsf.reaction_factor",
                    default=0.5,
                    minimum=0.0,
                    maximum=1.0,
                ),
                temperature_initial=(
                    float(ialns_tsf["temperature_initial"])
                    if ialns_tsf.get("temperature_initial") is not None
                    else None
                ),
                temperature_min=optional_float(
                    ialns_tsf,
                    "temperature_min",
                    path="ialns_tsf.temperature_min",
                    default=1e-3,
                    minimum=0.0,
                ),
                annealing_coefficient=optional_float(
                    ialns_tsf,
                    "annealing_coefficient",
                    path="ialns_tsf.annealing_coefficient",
                    default=0.9975,
                    minimum=0.0,
                    maximum=1.0,
                ),
                roulette_exponent=optional_int(
                    ialns_tsf, "roulette_exponent", path="ialns_tsf.roulette_exponent", default=2, minimum=1
                ),
                tabu_length=optional_int(
                    ialns_tsf, "tabu_length", path="ialns_tsf.tabu_length", default=9, minimum=0
                ),
                tabu_decrement=optional_int(
                    ialns_tsf, "tabu_decrement", path="ialns_tsf.tabu_decrement", default=1, minimum=1
                ),
                feedback_penalty=optional_float(
                    ialns_tsf,
                    "feedback_penalty",
                    path="ialns_tsf.feedback_penalty",
                    default=1.0,
                    minimum=0.0,
                ),
                reallocation_patience=optional_int(
                    ialns_tsf,
                    "reallocation_patience",
                    path="ialns_tsf.reallocation_patience",
                    default=50,
                    minimum=1,
                ),
                conflict_weight_time=optional_float(
                    ialns_tsf,
                    "conflict_weight_time",
                    path="ialns_tsf.conflict_weight_time",
                    default=1.0,
                    minimum=0.0,
                ),
                conflict_weight_load=optional_float(
                    ialns_tsf,
                    "conflict_weight_load",
                    path="ialns_tsf.conflict_weight_load",
                    default=1.0,
                    minimum=0.0,
                ),
                conflict_weight_attitude=optional_float(
                    ialns_tsf,
                    "conflict_weight_attitude",
                    path="ialns_tsf.conflict_weight_attitude",
                    default=1.0,
                    minimum=0.0,
                ),
                seed=optional_int(ialns_tsf, "seed", path="ialns_tsf.seed", default=0),
                resource_level=optional_string(ialns_tsf, "resource_level", path="ialns_tsf.resource_level") or "satellite",
            ),
            ehe_dcf=EheDcfConfig(
                iterations=optional_int(
                    ehe_dcf, "iterations", path="ehe_dcf.iterations", default=50, minimum=0
                ),
                alpha=optional_float(
                    ehe_dcf, "alpha", path="ehe_dcf.alpha", default=1.0, minimum=0.0
                ),
                beta=optional_float(
                    ehe_dcf, "beta", path="ehe_dcf.beta", default=1.0, minimum=0.0
                ),
                rho=optional_float(
                    ehe_dcf, "rho", path="ehe_dcf.rho", default=0.1, minimum=0.0, maximum=1.0
                ),
                pheromone_dilution=optional_float(
                    ehe_dcf,
                    "pheromone_dilution",
                    path="ehe_dcf.pheromone_dilution",
                    default=1.0,
                    minimum=0.0,
                ),
                tabu_length=optional_int(
                    ehe_dcf, "tabu_length", path="ehe_dcf.tabu_length", default=5, minimum=0
                ),
                tabu_decrement=optional_int(
                    ehe_dcf, "tabu_decrement", path="ehe_dcf.tabu_decrement", default=1, minimum=1
                ),
                priority_decay=optional_float(
                    ehe_dcf,
                    "priority_decay",
                    path="ehe_dcf.priority_decay",
                    default=1.0,
                    minimum=0.0,
                ),
                status_weight_load=optional_float(
                    ehe_dcf,
                    "status_weight_load",
                    path="ehe_dcf.status_weight_load",
                    default=1.0,
                    minimum=0.0,
                ),
                status_weight_conflict=optional_float(
                    ehe_dcf,
                    "status_weight_conflict",
                    path="ehe_dcf.status_weight_conflict",
                    default=1.0,
                    minimum=0.0,
                ),
                resource_level=optional_string(ehe_dcf, "resource_level", path="ehe_dcf.resource_level") or "pseudo_orbit",
                pseudo_orbit_period_s=optional_int(
                    ehe_dcf,
                    "pseudo_orbit_period_s",
                    path="ehe_dcf.pseudo_orbit_period_s",
                    default=5400,
                    minimum=1,
                ),
                max_exact_tasks_per_resource=optional_int(
                    ehe_dcf,
                    "max_exact_tasks_per_resource",
                    path="ehe_dcf.max_exact_tasks_per_resource",
                    default=12,
                    minimum=1,
                ),
                lower_solver=optional_string(ehe_dcf, "lower_solver", path="ehe_dcf.lower_solver") or "branch_and_bound",
                seed=optional_int(ehe_dcf, "seed", path="ehe_dcf.seed", default=0),
            ),
            sfmodbo=SfmodboConfig(
                iterations=optional_int(
                    sfmodbo, "iterations", path="sfmodbo.iterations", default=300, minimum=1
                ),
                population_size=optional_int(
                    sfmodbo, "population_size", path="sfmodbo.population_size", default=80, minimum=4
                ),
                archive_size=optional_int(
                    sfmodbo, "archive_size", path="sfmodbo.archive_size", default=100, minimum=1
                ),
                seed=optional_int(sfmodbo, "seed", path="sfmodbo.seed", default=0),
                resource_level=optional_string(sfmodbo, "resource_level", path="sfmodbo.resource_level") or "satellite",
                imaging_energy_rate=optional_float(
                    sfmodbo, "imaging_energy_rate", path="sfmodbo.imaging_energy_rate", default=1.0, minimum=0.0
                ),
                slew_energy_rate=optional_float(
                    sfmodbo, "slew_energy_rate", path="sfmodbo.slew_energy_rate", default=0.1, minimum=0.0
                ),
                profit_weight=optional_float(
                    sfmodbo, "profit_weight", path="sfmodbo.profit_weight", default=1.0, minimum=0.0
                ),
                energy_weight=optional_float(
                    sfmodbo, "energy_weight", path="sfmodbo.energy_weight", default=1.0, minimum=0.0
                ),
                load_weight=optional_float(
                    sfmodbo, "load_weight", path="sfmodbo.load_weight", default=1.0, minimum=0.0
                ),
                w_min=optional_float(
                    sfmodbo, "w_min", path="sfmodbo.w_min", default=0.2, minimum=0.0, maximum=1.0
                ),
                w_max=optional_float(
                    sfmodbo, "w_max", path="sfmodbo.w_max", default=0.9, minimum=0.0, maximum=1.0
                ),
                attenuation_alpha=optional_float(
                    sfmodbo, "attenuation_alpha", path="sfmodbo.attenuation_alpha", default=3.0, minimum=0.0
                ),
                cauchy_scale=optional_float(
                    sfmodbo, "cauchy_scale", path="sfmodbo.cauchy_scale", default=0.1, minimum=0.0
                ),
                theft_step_scale=optional_float(
                    sfmodbo, "theft_step_scale", path="sfmodbo.theft_step_scale", default=0.1, minimum=0.0
                ),
            ),
        ),
    )


def resolved_config(
    *,
    payload: dict[str, Any],
    algorithms: list[str],
    scheduler_config: SchedulerConfig,
) -> dict[str, Any]:
    inputs = require_mapping(payload, "inputs")
    run = require_mapping(payload, "run")
    return {
        "name": require_string(payload, "name"),
        "inputs": {
            "constellation": require_string(inputs, "constellation"),
            "taskset": require_string(inputs, "taskset"),
            "downlink": inputs.get("downlink"),
        },
        "run": {
            "algorithms": algorithms,
            "output": require_string(run, "output"),
            "horizon_s": scheduler_config.horizon_s,
            "scan_step_s": scheduler_config.scan_step_s,
        },
        "attitude": asdict(scheduler_config.attitude),
        "fulfillments": asdict(scheduler_config.fulfillments),
        "gnd_nss": asdict(scheduler_config.gnd_nss),
        "eagi": asdict(scheduler_config.eagi),
        "alns": asdict(scheduler_config.alns),
        "ialns_tsf": asdict(scheduler_config.ialns_tsf),
        "ehe_dcf": asdict(scheduler_config.ehe_dcf),
        "sfmodbo": asdict(scheduler_config.sfmodbo),
        "resources": asdict(scheduler_config.resources),
    }


def git_metadata() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.rstrip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}\n"
    return f"commit: {commit}\nstatus:\n{status}\n"


def build_test_paths(output_root: Path) -> ExperimentPaths:
    dated_output = Controller._date_scoped_path(output_root)
    date_dir = Controller._date_dir_for_path(dated_output)
    parts = dated_output.parts
    for index, part in enumerate(parts):
        if Controller._is_date_folder(part):
            relative = Path(*parts[index + 1 :])
            break
    else:
        relative = dated_output.name
    base = unique_test_dir(date_dir / "test" / relative)
    return ExperimentPaths(
        output=base,
        summary_output=base / "metrics_summary.csv",
        plot_output=base / "metrics_summary.png",
    )


def unique_test_dir(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 10_000):
        candidate = path.with_name(f"{path.name}_{index}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"too many existing test output directories for {path}")


def write_metadata(
    *,
    run_dir: Path,
    config_path: Path,
    resolved: dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, run_dir / "config.yaml")
    (run_dir / "resolved_config.json").write_text(
        json.dumps(resolved, indent=2),
        encoding="utf-8",
    )
    command = " ".join(["python", "-m", "experiments.run", str(config_path)])
    (run_dir / "command.txt").write_text(f"{command}\n", encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(git_metadata(), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    payload = load_yaml(config_path)
    validate_payload(payload)
    name = require_string(payload, "name")
    inputs = require_mapping(payload, "inputs")
    run = require_mapping(payload, "run")
    algorithms = parse_algorithms(run)
    scheduler_config = build_scheduler_config(payload)
    resolved = resolved_config(
        payload=payload,
        algorithms=algorithms,
        scheduler_config=scheduler_config,
    )

    output_root = Path(require_string(run, "output")) / name
    base_paths = ExperimentPaths(
        output=output_root,
        summary_output=output_root / "metrics_summary.csv",
        plot_output=output_root / "metrics_summary.png",
    )
    paths = build_test_paths(output_root) if args.test_run else Controller.prepare_paths(base_paths)
    run_dir = paths.output.with_suffix("") if paths.output.suffix else paths.output
    if args.dry_run:
        print(json.dumps({"resolved_config": resolved, "run_dir": str(run_dir)}, indent=2))
        return

    write_metadata(run_dir=run_dir, config_path=config_path, resolved=resolved)

    controller = Controller.from_files(
        constellation_path=require_string(inputs, "constellation"),
        taskset_path=require_string(inputs, "taskset"),
        config=scheduler_config,
    )
    rows = controller.run(
        algorithm=algorithms,
        paths=paths,
        date_scope=False,
    )
    print(json.dumps(rows, indent=2))
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
