from dataclasses import replace
from pathlib import Path

from NotOptimizedScenarios.nonopt_data import household_yaml_roots, load_inputs
from NotOptimizedScenarios.nonopt_simulation import simulate


def run(
    *, sim_yaml, profiles_csv, dhw_profiles_csv, out_dir, max_users,
    case_name, community_settlement, rule_based_boiler, boiler_tariff,
    bess_share_pct, sharing_mode, pv_ratio, hp_profiles_csv=None,
    hp_mode=None, hp_input_users=None, hp_share_pct=None, hp_seed=42,
):
    generated_users = None
    hp_mode = hp_mode or ("csv" if hp_profiles_csv is not None else "off")
    if hp_mode == "generated":
        from HeatPump.yaml_generator import generate
        from Utility.configuration import config

        candidates = household_yaml_roots(Path(sim_yaml))
        input_users = Path(hp_input_users) if hp_input_users is not None else next(
            (path for path in candidates if any(path.glob("*.yaml")) or any(path.glob("*.yml"))),
            None,
        )
        if input_users is None:
            raise FileNotFoundError("A generáláshoz nem található háztartási YAML-mappa.")
        if hp_share_pct is None:
            hp_share_pct = config.getfloat("scenario", "heat_pump_share_pct")
        generated = Path(out_dir) / "generated_heat_pumps"
        generate(input_users, generated, Path(profiles_csv), share_pct=hp_share_pct, seed=hp_seed)
        generated_users = generated / "Users"
        hp_profiles_csv = generated / "heat_pump_profiles.csv"

    data = load_inputs(
        sim_yaml, profiles_csv, dhw_profiles_csv, max_users=max_users,
        hp_profiles_csv=hp_profiles_csv, user_yaml_dir=generated_users,
    )
    result = simulate(
        replace(data, e_pv=data.e_pv * pv_ratio),
        case_name=case_name, out_dir=out_dir, community_settlement=community_settlement,
        rule_based_boiler=rule_based_boiler, boiler_tariff=boiler_tariff,
        bess_share_pct=bess_share_pct, sharing_mode=sharing_mode,
        hp_baseline=hp_profiles_csv is not None,
        hp_tariff_mode="PV_A_ELSE_GEO" if case_name.startswith("1d-") else "GEO",
        cyclic_bess=True,
        hp_mode=hp_mode,
    )
    return result["summary"]
