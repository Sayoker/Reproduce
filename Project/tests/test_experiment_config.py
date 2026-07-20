from __future__ import annotations

import unittest
from pathlib import Path

from experiments.run import (
    build_scheduler_config,
    load_yaml,
    parse_algorithms,
    validate_payload,
)


CONFIG_PATH = Path(
    "experiments/configs/eagi/final_line_charts/"
    "final_taskscale_eagi_10sat_300task_step300_refine60.yaml"
)


class ExperimentConfigTest(unittest.TestCase):
    def load_config(self) -> dict:
        return load_yaml(CONFIG_PATH)

    def test_all_saved_configs_validate(self) -> None:
        for config_path in sorted(Path("experiments/configs").rglob("*.yaml")):
            with self.subTest(config=str(config_path)):
                validate_payload(load_yaml(config_path))

    def test_final_eagi_config_resolves_expected_values(self) -> None:
        payload = self.load_config()

        validate_payload(payload)
        config = build_scheduler_config(payload)

        self.assertEqual(config.scan_step_s, 300)
        self.assertEqual(config.eagi.candidate_refinement_step_s, 60)

    def test_fulfillment_limit_can_be_disabled(self) -> None:
        payload = self.load_config()
        payload["fulfillments"]["limit_per_pair"] = False

        validate_payload(payload)
        config = build_scheduler_config(payload)

        self.assertFalse(config.fulfillments.limit_per_pair)

    def test_memory_capacity_override_resolves(self) -> None:
        payload = self.load_config()
        payload["resources"] = {"memory_capacity_per_satellite": 1200.0}

        validate_payload(payload)
        config = build_scheduler_config(payload)

        self.assertEqual(config.resources.memory_capacity_per_satellite, 1200.0)

    def test_bad_memory_capacity_is_rejected(self) -> None:
        payload = self.load_config()
        payload["resources"] = {"memory_capacity_per_satellite": -1.0}

        with self.assertRaisesRegex(
            ValueError,
            "resources.memory_capacity_per_satellite",
        ):
            validate_payload(payload)

    def test_unknown_field_reports_path(self) -> None:
        payload = self.load_config()
        payload["run"]["scan_steps"] = 30

        with self.assertRaisesRegex(ValueError, "unknown field.*run.*scan_steps"):
            validate_payload(payload)

    def test_bad_bool_is_rejected(self) -> None:
        payload = self.load_config()
        payload["attitude"]["initial_slew_from_nadir"] = "false"

        with self.assertRaisesRegex(ValueError, "attitude.initial_slew_from_nadir"):
            validate_payload(payload)

    def test_duplicate_algorithms_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate algorithm"):
            parse_algorithms({"algorithms": ["greedy", "greedy"]})

    def test_missing_input_path_is_rejected(self) -> None:
        payload = self.load_config()
        payload["inputs"]["taskset"] = "data/benchmark/missing.json"

        with self.assertRaisesRegex(ValueError, "inputs.taskset does not exist"):
            validate_payload(payload)


if __name__ == "__main__":
    unittest.main()
