import argparse
import json
from dataclasses import asdict
from pathlib import Path

from Scenarios import get_scenario, list_scenarios, run_scenario


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a RecOpt_v2 scenario.")
    parser.add_argument("code", nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--describe")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--sim", dest="sim_yaml", type=Path)
    parser.add_argument("--profiles", dest="profiles_csv", type=Path)
    parser.add_argument("--dhw-profiles", dest="dhw_profiles_csv", type=Path)
    parser.add_argument("--hp-profiles", dest="hp_profiles_csv", type=Path)
    parser.add_argument("--hp-mode", choices=("off", "csv", "generated"),
                        help="Heat-pump input for 0-I and 0-K.")
    parser.add_argument("--hp-input-users", type=Path)
    parser.add_argument("--hp-share-pct", type=float)
    parser.add_argument("--hp-seed", type=int)
    parser.add_argument("--out", dest="out_dir", type=Path)
    parser.add_argument("--max-users", type=int)
    parser.add_argument("--solver", choices=("cbc", "gurobi"))
    parser.add_argument("--boiler-timing", choices=("master", "architecture"))
    parser.add_argument("--boiler-mode", choices=("measured", "pv-model"),
                        help="Boiler profile in 1d-I and 1d-K (default: pv-model).")
    parser.add_argument("--boiler-tariff", choices=("A", "B"))
    parser.add_argument("--objective", choices=("bill", "grid"))
    parser.add_argument("--allow-grid-charge-for-min-soc", action=argparse.BooleanOptionalAction)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lp", dest="run_lp", action="store_true", default=None)
    mode.add_argument("--mip", dest="run_lp", action="store_false")
    options = vars(parser.parse_args(argv))
    code = options.pop("code")
    listing = options.pop("list")
    describe = options.pop("describe")
    if listing:
        for scenario in list_scenarios():
            print(f"{scenario.code}  {scenario.purpose}")
    elif describe:
        print(json.dumps(asdict(get_scenario(describe)), ensure_ascii=False, indent=2))
    elif code:
        result = run_scenario(code, **{key: value for key, value in options.items() if value is not None})
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        parser.error("Provide a scenario code, --list or --describe.")


if __name__ == "__main__":
    main()
