"""Check a synthetic tables job without comparing it to performance targets."""
import argparse
import json
from pathlib import Path

import check_diagnostics
import check_tables
from verify_registered_artifacts import distinct_seeds, verify

FOCAL = "crowdhuman_r50_fpn_focal"


def cases(runs):
    for seed in range(1, 6):
        yield ("full" if seed == 1 else "budgets"), runs / FOCAL / f"seed{seed}"
    yield "timing", runs / "timing" / FOCAL
    for mode in ("no_rescue", "no_transitivity", "no_mass_loss", "no_price"):
        yield mode, runs / "mechanisms" / mode / "seed1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    parser.add_argument("--complete", action="store_true", help="Require all settings and table sections")
    args = parser.parse_args()
    maps = [item.split("=", 1) for item in args.path_map]
    if any(len(pair) != 2 or not all(pair) for pair in maps):
        parser.error("Use --path-map OLD=NEW")
    errors, seeds = [], []
    for mode, folder in cases(args.job / "runs"):
        path = folder / "diagnostics/diagnostics.jsonl"
        try:
            rows, issues = check_diagnostics.read(path, mode)
            info, problems = verify(path, rows, mode, maps, rehearsal=True)
            errors.extend(f"{folder}: {issue}" for issue in issues + problems)
            if mode in ("full", "budgets"):
                seeds.append(info)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"{folder}: {exc}")
    errors.extend(distinct_seeds(seeds))
    try:
        errors.extend(check_tables.check(args.job / "tables/tables.json",
                                         args.complete or (args.job / "exports.list").exists()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(str(exc))
    print(json.dumps({"synthetic_only": True, "errors": errors}, indent=2))
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
