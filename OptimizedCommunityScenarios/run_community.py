import numpy as np

from InputReading import read_simulation_inputs
from OptimizedCommunityScenarios.optimize_community import optimize_community, save_community_results
from Utility.configuration import config


def run(
    *, sim_yaml, profiles_csv, dhw_profiles_csv, out_dir, max_users,
    bess_share_pct, sharing_mode, objective, run_lp, pv_ratio, solver=None,
):
    if not 0 <= bess_share_pct <= 100:
        raise ValueError("bess_share_pct must be between 0 and 100")
    data = read_simulation_inputs(
        sim_yaml, profiles_csv, dhw_profiles_csv,
        max_users=max_users, dt=config.getfloat("simulation", "dt_hours"),
    )
    pv = data.p_pv_kw * pv_ratio
    eligible = np.flatnonzero((pv.sum(axis=0) > 1e-9) & data.has_bess_config)
    enabled = np.zeros(data.n_users, dtype=bool)
    enabled[eligible[:round(len(eligible) * bess_share_pct / 100)]] = True
    selected_solver = (solver or config.getstring("optimization", "solver", fallback="auto")).lower()
    if selected_solver == "auto":
        selected_solver = config.getstring("optimization", "fallback_solver", fallback="CBC").lower()
    result = optimize_community(
        pv, data.p_ue_kw, data.p_dhw_kw, data.p_el_heater_kw.copy(),
        user_names=data.user_names, hss_enabled=data.has_hss_config & data.has_dhw_profile,
        bess_enabled=enabled, size_elh=data.size_elh, vol_hss_water=data.vol_hss_water,
        size_bess=data.size_bess, dt=data.dt, T_env=data.T_env, T_max=data.T_max,
        T_abs_min=np.maximum(data.T_in, 10.0), T_in=data.T_in, T_comfort=data.T_out,
        a_hss=data.a_hss, eta_elh=data.eta_elh, eta_bess_in=data.eta_bess_in,
        eta_bess_out=data.eta_bess_out, eta_bess_stor=data.eta_bess_stor,
        soc_bess_min=data.soc_bess_min, soc_bess_max=data.soc_bess_max,
        t_bess_min=data.t_bess_min, sharing_mode=sharing_mode, objective=objective,
        run_lp=run_lp, solver=selected_solver, cyclic_bess=True,
    )
    save_community_results(result, out_dir, save_user_timeseries=True)
    return result["summary"]
