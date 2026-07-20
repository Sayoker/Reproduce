from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    horizon_s: int = 3600
    scan_step_s: int = 10


@dataclass(frozen=True)
class AttitudeConfig:
    max_off_nadir_deg: float = 60.0
    max_slew_rate_deg_s: float = 1.0
    settling_time_s: float = 0.0
    initial_slew_from_nadir: bool = False


@dataclass(frozen=True)
class ResourceConfig:
    downlink_path: str | None = None
    memory_capacity_per_satellite: float | None = None


@dataclass(frozen=True)
class FulfillmentConfig:
    max_per_pair: int = 3
    limit_per_pair: bool = True


@dataclass(frozen=True)
class GndNssConfig:
    rho: int = 5
    iterations: int = 20
    unassign_probability: float = 0.7
    seed: int = 0
    initial_solution: str = "decomposition"


@dataclass(frozen=True)
class EagiConfig:
    backend: str = "simple"
    resolution_deg: float = 1.0
    h3_resolution: int = 2
    h3_coverage_ring_extra: int = 1
    task_neighbor_radius: int = 0
    planning_neighbor_radius: int = 1
    candidate_refinement_step_s: int = 0
    candidate_refinement_window_s: int = 0


@dataclass(frozen=True)
class AlnsConfig:
    iterations: int = 500
    removal_fraction: float = 0.1
    segment_size: int = 50
    reaction_factor: float = 0.5
    annealing_coefficient: float = 0.9975
    seed: int = 0


@dataclass(frozen=True)
class IalnsTsfConfig:
    iterations: int = 1000
    removal_fraction: float = 0.1
    operator_update_interval: int = 50
    reaction_factor: float = 0.5
    temperature_initial: float | None = None
    temperature_min: float = 1e-3
    annealing_coefficient: float = 0.9975
    roulette_exponent: int = 2
    tabu_length: int = 9
    tabu_decrement: int = 1
    feedback_penalty: float = 1.0
    reallocation_patience: int = 50
    conflict_weight_time: float = 1.0
    conflict_weight_load: float = 1.0
    conflict_weight_attitude: float = 1.0
    seed: int = 0
    resource_level: str = "satellite"


@dataclass(frozen=True)
class EheDcfConfig:
    iterations: int = 50
    alpha: float = 1.0
    beta: float = 1.0
    rho: float = 0.1
    pheromone_dilution: float = 1.0
    tabu_length: int = 5
    tabu_decrement: int = 1
    priority_decay: float = 1.0
    status_weight_load: float = 1.0
    status_weight_conflict: float = 1.0
    resource_level: str = "pseudo_orbit"
    pseudo_orbit_period_s: int = 5400
    max_exact_tasks_per_resource: int = 12
    lower_solver: str = "branch_and_bound"
    seed: int = 0


@dataclass(frozen=True)
class SfmodboConfig:
    iterations: int = 300
    population_size: int = 80
    archive_size: int = 100
    seed: int = 0
    resource_level: str = "satellite"
    imaging_energy_rate: float = 1.0
    slew_energy_rate: float = 0.1
    profit_weight: float = 1.0
    energy_weight: float = 1.0
    load_weight: float = 1.0
    w_min: float = 0.2
    w_max: float = 0.9
    attenuation_alpha: float = 3.0
    cauchy_scale: float = 0.1
    theft_step_scale: float = 0.1


@dataclass(frozen=True)
class AlgorithmConfig:
    gnd_nss: GndNssConfig = GndNssConfig()
    eagi: EagiConfig = EagiConfig()
    alns: AlnsConfig = AlnsConfig()
    ialns_tsf: IalnsTsfConfig = IalnsTsfConfig()
    ehe_dcf: EheDcfConfig = EheDcfConfig()
    sfmodbo: SfmodboConfig = SfmodboConfig()


@dataclass(frozen=True)
class SchedulerConfig:
    run: RunConfig = RunConfig()
    attitude: AttitudeConfig = AttitudeConfig()
    resources: ResourceConfig = ResourceConfig()
    fulfillments: FulfillmentConfig = FulfillmentConfig()
    algorithms: AlgorithmConfig = AlgorithmConfig()

    @property
    def horizon_s(self) -> int:
        return self.run.horizon_s

    @property
    def scan_step_s(self) -> int:
        return self.run.scan_step_s

    @property
    def gnd_nss(self) -> GndNssConfig:
        return self.algorithms.gnd_nss

    @property
    def eagi(self) -> EagiConfig:
        return self.algorithms.eagi

    @property
    def alns(self) -> AlnsConfig:
        return self.algorithms.alns

    @property
    def ialns_tsf(self) -> IalnsTsfConfig:
        return self.algorithms.ialns_tsf

    @property
    def ehe_dcf(self) -> EheDcfConfig:
        return self.algorithms.ehe_dcf

    @property
    def sfmodbo(self) -> SfmodboConfig:
        return self.algorithms.sfmodbo
