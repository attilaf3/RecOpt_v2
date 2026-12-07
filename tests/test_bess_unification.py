import importlib.util
import unittest
import numpy as np

READY = all(importlib.util.find_spec(name) is not None for name in ("pulp", "yaml"))
if READY:
    from Optimization.runtime import OptimizationSolveError
    from OptimizedIndividualScenarios.individual_optimizer import optimize_household


@unittest.skipUnless(READY, "PuLP and PyYAML required")
class BessUnificationTests(unittest.TestCase):
    def test_minimum_guard_is_opt_in_and_exact_even_in_lp_mode(self):
        for lp in (False, True):
            kwargs = dict(include_boiler=False, include_bess=True, size_bess=1,
                soc_bess_min=0.1, soc_bess_init=0.1, eta_bess_stor=0.9,
                eta_bess_in=1, eta_bess_out=1, dt=1, run_lp=lp, msg=False)
            with self.assertRaises(OptimizationSolveError):
                optimize_household([0], [1], [0], **kwargs)
            result = optimize_household([0], [1], [0], **kwargs,
                allow_grid_charge_for_min_soc=True)
            np.testing.assert_allclose(result["p_grid_bess"], [0.01], atol=1e-6)
            np.testing.assert_allclose(result["e_bess_boundary"], [0.1,0.1], atol=1e-6)


    def test_open_horizon_and_unrestricted_grid_charge_rejected(self):
        with self.assertRaises(ValueError):
            optimize_household([0], [1], [0], bess_terminal="open")
        with self.assertRaises(ValueError):
            optimize_household([0], [1], [0], bess_grid_charge="unrestricted")
