import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Scenarios import (
    ScenarioError,
    ScenarioIncompleteError,
    ScenarioNotFoundError,
    build_execution_plan,
    get_scenario,
    list_scenarios,
    normalize_scenario_code,
    run_scenario,
)


EXPECTED_CODES = ("0-I", "0-K", "1d-I", "1d-K", "3d-I", "4d-K-E", "4d-K-C")


class ScenarioManagerTests(unittest.TestCase):
    def test_registry_contains_every_official_code(self):
        self.assertEqual(tuple(item.code for item in list_scenarios()), EXPECTED_CODES)
        self.assertEqual(normalize_scenario_code("4D_k_c"), "4d-K-C")

    def test_0_i_maps_to_individual_baseline(self):
        plan = build_execution_plan("0-I")
        self.assertEqual(plan.runner, "nonoptimized_individual")
        self.assertFalse(plan.kwargs["community_settlement"])
        self.assertFalse(plan.kwargs["rule_based_boiler"])
        self.assertEqual(plan.kwargs["bess_share_pct"], 0)
        self.assertEqual(plan.kwargs["boiler_tariff"], "B")

    def test_master_optimized_scenarios_select_objectives(self):
        plan = build_execution_plan("3d-I")
        self.assertEqual(plan.kwargs["settlement_mode"], "individual")
        self.assertEqual(plan.kwargs["boiler_tariff"], "A")
        self.assertEqual(build_execution_plan("4d-K-E").kwargs["objective"], "grid")
        self.assertEqual(build_execution_plan("4d-K-C").kwargs["objective"], "bill")

    def test_reference_heat_pump_modes(self):
        for code in ("0-I", "0-K"):
            self.assertEqual(build_execution_plan(code).kwargs["hp_mode"], "off")
            csv = build_execution_plan(code, hp_mode="csv", hp_profiles_csv=Path("hp.csv"))
            self.assertEqual(csv.kwargs["hp_profiles_csv"], Path("hp.csv"))
            generated = build_execution_plan(code, hp_mode="generated", hp_share_pct=40)
            self.assertEqual(generated.kwargs["hp_share_pct"], 40)
            with self.assertRaises(ScenarioError):
                build_execution_plan(code, hp_mode="csv")
        with self.assertRaises(ScenarioError):
            build_execution_plan("1d-I", hp_mode="generated")

    def test_rule_based_cases_can_use_measured_boiler_with_bess(self):
        for code in ("1d-I", "1d-K"):
            with self.subTest(code=code):
                modeled = build_execution_plan(code, bess_share_pct=40).kwargs
                measured = build_execution_plan(code, boiler_mode="measured", bess_share_pct=40).kwargs
                self.assertTrue(modeled["rule_based_boiler"])
                self.assertFalse(measured["rule_based_boiler"])
                self.assertEqual((modeled["boiler_tariff"], measured["boiler_tariff"]), ("A", "B"))
                self.assertEqual(measured["bess_share_pct"], 40)

    def test_removed_codes_and_partial_scenarios_are_guarded(self):
        for code in ("3d-K", "4d-I", "5d-K"):
            with self.assertRaises(ScenarioNotFoundError):
                build_execution_plan(code)
        with self.assertRaises(ScenarioIncompleteError):
            run_scenario("3d-I")

    def test_unknown_override_is_rejected(self):
        with self.assertRaises(ScenarioError):
            build_execution_plan("0-I", typo_option=True)

    def test_successful_run_writes_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("Scenarios.scenario_manager._resolve_runner", return_value=lambda **kwargs: {"ok": True}):
                result = run_scenario("0-I", out_dir=directory, max_users=2)
            self.assertTrue(result["ok"])
            manifest = json.loads((Path(directory) / "scenario_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["definition"]["code"], "0-I")
            self.assertEqual(manifest["runtime"]["max_users"], 2)


if __name__ == "__main__":
    unittest.main()
