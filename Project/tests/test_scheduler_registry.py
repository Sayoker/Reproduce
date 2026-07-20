from __future__ import annotations

import unittest

from algorithms import RECOMMENDED_SCHEDULERS, SCHEDULER_GROUPS, SCHEDULERS


class SchedulerRegistryTest(unittest.TestCase):
    def test_expected_schedulers_are_registered(self) -> None:
        expected = {
            "alns",
            "eagi_coverage_alns",
            "eagi_coverage_greedy",
            "eagi_cell_neighborhood_alns",
            "eagi_cell_priority_alns",
            "eagi_greedy",
            "greedy",
            "geometry_full_greedy",
        }

        self.assertEqual(set(SCHEDULERS), expected)


    def test_scheduler_groups_cover_minimal_package(self) -> None:
        groups = {name: {scheduler.name for scheduler in schedulers} for name, schedulers in SCHEDULER_GROUPS.items()}

        self.assertEqual(set(groups), {"baselines", "eagi", "metaheuristics"})
        self.assertEqual(set().union(*groups.values()), set(SCHEDULERS))

    def test_recommended_schedulers_are_compact(self) -> None:
        self.assertEqual(
            set(RECOMMENDED_SCHEDULERS),
            {
                "alns",
                "eagi_coverage_alns",
                "eagi_coverage_greedy",
                "eagi_greedy",
                "greedy",
            },
        )

    def test_scheduler_names_match_registry_keys(self) -> None:
        for name, scheduler in SCHEDULERS.items():
            with self.subTest(scheduler=name):
                self.assertEqual(scheduler.name, name)


if __name__ == "__main__":
    unittest.main()
