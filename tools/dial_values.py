#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from dialdet.objective import exchange_boundary
from dialdet.solver import SolverConfig, allocate
from dialdet.tables import load_specification, paper

TOLERANCE = 1e-9


class Ledger:
    def __init__(self):
        self.entries = []

    def add(self, kind, name, ok, detail=""):
        self.entries.append({"kind": kind, "name": name, "ok": bool(ok), "detail": detail})

    def identity(self, name, ok, detail=""):
        self.add("identity", name, ok, detail)

    def warning(self, name, ok, detail=""):
        self.add("warning", name, ok, detail)

    def failures(self):
        return [e for e in self.entries if e["kind"] == "identity" and not e["ok"]]

    def warnings(self):
        return [e for e in self.entries if e["kind"] == "warning" and not e["ok"]]


def settings_by_key(values):
    return {row["key"]: row for row in values["settings"]}


def check_identities(values, spec, ledger):
    primary = str(spec["primary_budget"])
    for row in settings_by_key(values).values():
        if "native_invariants" in row:
            ledger.identity(f"{row['key']}: |G| >= H >= Q >= C >= Cev, native", row["native_invariants"] == 0,
                            f"{row['native_invariants']} violating images")
        for method, count in row["budgets"].get(primary, {}).get("invariants", {}).items():
            ledger.identity(f"{row['key']}: |G| >= H >= Q >= C >= Cev, {method}", count == 0, f"{count} violating images")
        for budget, entry in row["budgets"].items():
            flip = -1. if row["metric"] == "MR-2" else 1.
            ledger.identity(f"{row['key']} K={budget}: delta = S - L", abs(flip * (entry["S"] - entry["L"]) - entry["delta"]) < 1e-6,
                            f"S {entry['S']:.4f}, L {entry['L']:.4f}, delta {entry['delta']:.4f}")
    settings = settings_by_key(values)
    focal = settings.get(spec["focal"])
    mechanisms = values.get("mechanisms") or {}
    if focal and "F_S_on" in mechanisms.get("cells", {}):
        ledger.identity("factorial full cell = Table 1 focal S", abs(mechanisms["cells"]["F_S_on"] - focal["budgets"][primary]["S"]) < 1e-6,
                        f"{mechanisms['cells']['F_S_on']:.4f} vs {focal['budgets'][primary]['S']:.4f}")
    contrasts = {c["name"]: c for c in mechanisms.get("contrasts", [])}
    if "removal_M" in contrasts and "mass_loss" in contrasts:
        ledger.identity("mass-loss removal = mass-loss contrast",
                        abs(contrasts["removal_M"]["estimate"] - contrasts["mass_loss"]["estimate"]) < 1e-9,
                        f"{contrasts['removal_M']['estimate']:.4f} vs {contrasts['mass_loss']['estimate']:.4f}")
    diagnostics = values.get("diagnostics") or {}
    if focal and spec["deployed_seed"] in focal["seeds"]:
        deployed = focal["budgets"][primary]["misses_S_seeds"][focal["seeds"].index(spec["deployed_seed"])]
        oracle = diagnostics.get("oracle_misses") or {}
        if oracle.get("learned") is not None:
            ledger.identity("oracle first bar = focal Q - C of the deployed encoder", oracle["learned"] == deployed,
                            f"{oracle['learned']} vs {deployed}")
        origin = (diagnostics.get("corruption_misses") or {}).get("deployed", {})
        for key, value in origin.items():
            if key.endswith("@0"):
                ledger.identity(f"corruption origin {key} = focal Q - C of the deployed encoder", value == deployed,
                                f"{value} vs {deployed}")
    certificates = diagnostics.get("certificates")
    if certificates:
        total = sum(v for v in certificates["status"].values() if v is not None)
        ledger.identity("status shares sum to one", abs(total - 100.) < 1e-6, f"{total:.6f}%")
    work = diagnostics.get("workload")
    if work and work.get("stages_ms") and work["total_ms"]["mean"] is not None:
        total = sum(work["stages_ms"].values())
        ledger.identity("stage times sum to the total", abs(total - work["total_ms"]["mean"]) < 1e-6,
                        f"{total:.6f} vs {work['total_ms']['mean']:.6f} ms")
    budgets = diagnostics.get("budgets") or {}
    for budget, entry in budgets.items():
        if entry["admissions"] is not None and entry["replacements"] is not None and entry["replacement_share"] is not None:
            expected = 100 * entry["replacements"] / max(entry["admissions"] + entry["replacements"], 1e-12)
            ledger.identity(f"K={budget}: replacement share from admissions and replacements",
                            abs(expected - entry["replacement_share"]) < 1e-6, f"{expected:.4f} vs {entry['replacement_share']:.4f}")
    risk = values.get("risk")
    if risk and risk.get("selected"):
        for key in ("waste", "shortfall", "shortfall_hp"):
            b = risk[key]
            h = math.log(2 * b["hypotheses"] / b["alpha"])
            raw = b["mean"] + math.sqrt(2 * b["sample_variance"] * h / b["n"]) + 7 * h / (3 * (b["n"] - 1))
            ledger.identity(f"risk bound (9), {key}", abs(min(1., raw) - b["upper"]) < 1e-12, f"U = {b['upper']:.5f}")
    check_boundary(ledger)


def check_boundary(ledger, steps=40):
    cases = [(.9, .85, .3), (.9, .85, .6), (.9, .85, .8), (.9, .7, .5), (.9, .6, .4), (.8, .8, .75), (.95, .5, .45)]
    for qi, qi_prime, qj in cases:
        closed = exchange_boundary(qi, qi_prime, qj)["affinity_boundary"]
        config = SolverConfig()

        def exchanged(affinity):
            r = np.eye(3)
            r[0, 1] = r[1, 0] = affinity
            chosen = allocate(np.asarray([qi, qi_prime, qj]), r, 2, [0, 1, 2], config)["selected"]
            return sorted(chosen) == [0, 2]

        if exchanged(0.):
            found = 0.
        elif not exchanged(1.):
            found = 1.
        else:
            low, high = 0., 1.
            for _ in range(steps):
                middle = (low + high) / 2
                if exchanged(middle):
                    high = middle
                else:
                    low = middle
            found = high
        ledger.identity(f"K=2 boundary at q=({qi}, {qi_prime}, {qj}): enumeration = closed form (C.3)", abs(found - closed) < 1e-4,
                        f"enumeration {found:.6f}, closed form {closed:.6f}")


def check_statements(values, spec, ledger):
    primary, small = str(spec["primary_budget"]), str(spec["small_budget"])
    settings = settings_by_key(values)
    rows = [row for row in settings.values() if primary in row["budgets"] and small in row["budgets"]]
    if rows:
        ledger.warning("every point estimate is positive at both budgets",
                       all(row["budgets"][primary]["delta"] > 0 and row["budgets"][small]["delta"] > 0 for row in rows))
        ledger.warning("the gain at K = 10 exceeds the gain at K = 100 in every setting",
                       all(row["budgets"][small]["delta"] > row["budgets"][primary]["delta"] for row in rows))
        survivors = sorted(row["key"] for row in rows if row["budgets"][primary].get("survives_holm"))
        ledger.warning(f"the K = 100 gains surviving Holm are the {len(spec['holm_survivors_k100'])} NMS-based COCO and CrowdHuman settings",
                       survivors == sorted(spec["holm_survivors_k100"]), ", ".join(survivors))
        ledger.warning("every K = 10 gain survives Holm", all(row["budgets"][small].get("survives_holm") for row in rows))
    regression = values.get("regression") or {}
    if regression.get("leave_out") and None not in (regression["leave_out"].get("predicted"), regression["leave_out"].get("observed")):
        lo = regression["leave_out"]
        ledger.warning("leave-focal-out prediction inside its 95% prediction interval", lo["inside"],
                       f"predicted {lo['predicted']:.3f}, observed {lo['observed']:.3f}")
    risk = values.get("risk")
    if risk and risk.get("selected"):
        for key in ("waste", "shortfall"):
            ledger.warning(f"risk bound of {key} within its target", risk[key]["upper"] <= risk["targets"][key],
                           f"U = {risk[key]['upper']:.4f}, target {risk['targets'][key]}")
    table2 = values.get("table2")
    if table2:
        rows2 = table2["rows"]
        others = [m for m in rows2 if m != "dialdet"]
        ledger.warning("DIAL-Det S has the highest frozen AP50 of Table 2", all(rows2["dialdet"]["AP50"] > rows2[m]["AP50"] for m in others))
        ledger.warning("DIAL-Det S has the lowest MR-2 of Table 2", all(rows2["dialdet"]["MR-2"] < rows2[m]["MR-2"] for m in others))
        ledger.warning("DIAL-Det S has the highest JI of Table 2", all(rows2["dialdet"]["JI"] > rows2[m]["JI"] for m in others))
    diagnostics = values.get("diagnostics") or {}
    identity = diagnostics.get("identity") or {}
    full = identity.get("full")
    if full:
        if "no_rescue" in identity:
            ledger.warning("removing rescue edges raises fragmentation", identity["no_rescue"]["fragmentation"] > full["fragmentation"])
        if "no_transitivity" in identity:
            ledger.warning("gamma = 0 raises bridging and false merges",
                           identity["no_transitivity"]["bridging"] > full["bridging"] and identity["no_transitivity"]["merges"] > full["merges"])
        if "no_mass_loss" in identity:
            ledger.warning("beta = 0 raises the log-mass error and lowers the mass-robust share",
                           identity["no_mass_loss"]["log_mass_p90"] > full["log_mass_p90"]
                           and identity["no_mass_loss"]["mass_robust"] < full["mass_robust"])
    oracle = [(diagnostics.get("oracle_misses") or {}).get(name) for name in spec["diagnostics"]["oracles"]]
    if oracle and all(value is not None for value in oracle):
        ledger.warning("each oracle step lowers the shortfall", all(b <= a + 1e-12 for a, b in zip(oracle, oracle[1:])))
    budgets = diagnostics.get("budgets") or {}
    ks = sorted(int(k) for k in budgets)
    if len(ks) > 1:
        series = lambda key: [budgets[str(k)][key] for k in ks]
        ledger.warning("binding and full shares fall as K grows",
                       all(a >= b for a, b in zip(series("binding"), series("binding")[1:]))
                       and all(a >= b for a, b in zip(series("full"), series("full")[1:])))
        shares = [v for v in series("replacement_share") if v is not None]
        ledger.warning("the replacement share falls as K grows", all(a >= b for a, b in zip(shares, shares[1:])))
        for key, label in ((spec["focal"], "CrowdHuman"), (spec["high_pressure_gain_setting"], "COCO-HP")):
            row = settings.get(key)
            if row:
                gains = [row["budgets"][str(k)]["delta"] for k in ks if str(k) in row["budgets"]]
                ledger.warning(f"{label} gains fall as K grows", all(a >= b for a, b in zip(gains, gains[1:])))
    mechanisms = values.get("mechanisms") or {}
    tested = [c for c in mechanisms.get("contrasts", []) if c["test"]]
    if tested:
        ledger.warning("every factorial and removal contrast is positive", all(c["estimate"] > 0 for c in tested))
    clone = values.get("clone") or {}
    if {"unnormalized", "no_mass_loss", "dialdet"} <= set(clone):
        top = str(max(spec["clone"]["copies"]))
        drop = {name: abs(clone[name]["differences"][top]) for name in ("unnormalized", "no_mass_loss", "dialdet")}
        ledger.warning("normalization makes the report nearly blind to multiplicity",
                       drop["dialdet"] < drop["no_mass_loss"] < drop["unnormalized"],
                       ", ".join(f"{k} {v:.3f}" for k, v in drop.items()))


def flatten(prefix, value, out):
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and value is not None and math.isfinite(value):
        out[prefix] = value


def scalar_values(values, spec):
    out = {}
    settings = settings_by_key(values)
    for key, row in settings.items():
        for name in ("r_N", "native"):
            if name in row:
                out[f"table1.{key}.{name}"] = row[name]
        for budget, entry in row["budgets"].items():
            for name in ("L", "S", "delta", "half_width", "r_L", "r_S"):
                if name in entry:
                    out[f"table1.{key}.K{budget}.{name}"] = entry[name]
    if values["table1"].get("pooled_one_to_one"):
        flatten("table1.pooled_one_to_one", {k: v for k, v in values["table1"]["pooled_one_to_one"].items() if k != "settings"}, out)
    if values.get("table2"):
        for method, row in values["table2"]["rows"].items():
            flatten(f"table2.{method}", row, out)
    for section in ("risk", "regression", "mechanisms", "clone", "dense_groups"):
        if values.get(section):
            flatten(section, values[section], out)
    flatten("diagnostics", {k: v for k, v in (values.get("diagnostics") or {}).items()}, out)
    return out


SYNTHETIC_NOTE = "Synthetic execution check: every run comes from synthetic candidates. These numbers are not detection-benchmark results."


def mark_synthetic(output):
    for path in sorted(Path(output).rglob("*")):
        if path.suffix == ".dat":
            path.write_text("# " + SYNTHETIC_NOTE + "\n" + path.read_text())
        elif path.suffix == ".png":
            from PIL import Image, PngImagePlugin
            information = PngImagePlugin.PngInfo()
            information.add_text("Description", SYNTHETIC_NOTE)
            with Image.open(path) as image:
                image.load()
                image.save(path, pnginfo=information)


def write_macros(scalars, path, synthetic=False):
    lines = (["% " + SYNTHETIC_NOTE] if synthetic else []) + ["\\makeatletter", "\\providecommand{\\dv}[1]{\\csname dv@#1\\endcsname}"]
    for key, value in sorted(scalars.items()):
        digits = 1 if abs(value) >= 100 else 2 if abs(value) >= 1 else 3
        lines.append(f"\\expandafter\\def\\csname dv@{key}\\endcsname{{{paper(float(value), digits)}}}")
    lines.append("\\makeatother")
    Path(path).write_text("\n".join(lines).replace("−", "-") + "\n")


def write_blocks(values, spec, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    primary, small = str(spec["primary_budget"]), str(spec["small_budget"])
    lines = ["key dataset rN native L S delta100 w100 delta10 w10"]
    for row in values["table1"]["rows"]:
        top, low = row["budgets"].get(primary, {}), row["budgets"].get(small, {})
        lines.append(" ".join([row["key"], row["dataset"]] + [f"{v:.6f}" if isinstance(v, (int, float)) else "nan" for v in
                     (row.get("r_N"), row.get("native"), top.get("L"), top.get("S"), top.get("delta"), top.get("half_width"),
                      low.get("delta"), low.get("half_width"))]))
    (folder / "table1.dat").write_text("\n".join(lines) + "\n")
    diagnostics = values.get("diagnostics") or {}
    budgets = diagnostics.get("budgets") or {}
    if budgets:
        keys = ("binding", "full", "admissions", "replacements", "replacement_share", "refill")
        lines = ["K " + " ".join(keys)]
        for k in sorted(budgets, key=int):
            lines.append(k + " " + " ".join(f"{budgets[k][name]:.6f}" if budgets[k][name] is not None else "nan" for name in keys))
        (folder / "budgets.dat").write_text("\n".join(lines) + "\n")
    if diagnostics.get("oracle"):
        lines = ["step name misses shortfall"] + [f"{i} {name} {diagnostics['oracle_misses'][name]} {diagnostics['oracle'][name]:.6f}"
                                                  for i, name in enumerate(spec["diagnostics"]["oracles"])
                                                  if diagnostics["oracle"].get(name) is not None]
        (folder / "oracle.dat").write_text("\n".join(lines) + "\n")
    mechanisms = values.get("mechanisms") or {}
    if mechanisms.get("contrasts"):
        lines = ["name estimate w"] + [f"{c['name']} {c['estimate']:.6f} {c['half_width']:.6f}" for c in mechanisms["contrasts"]]
        (folder / "mechanisms.dat").write_text("\n".join(lines) + "\n")
    if values.get("clone"):
        copies = [str(c) for c in spec["clone"]["copies"]]
        lines = ["b " + " ".join(values["clone"])]
        for c in copies:
            lines.append(c + " " + " ".join(f"{v['differences'][c]:.6f}" for v in values["clone"].values()))
        (folder / "clone.dat").write_text("\n".join(lines) + "\n")
    regression = values.get("regression")
    if regression:
        lines = ["key rN recovered"] + [f"{k} {x:.6f} {y:.6f}" for k, x, y in zip(regression["settings"], regression["r_N"], regression["recovered"])]
        (folder / "regression.dat").write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="DIAL-Det value ledger: identities, orderings, warnings, tables and figures")
    parser.add_argument("--values", required=True, help="tables.json written by make-tables")
    parser.add_argument("--output", required=True)
    parser.add_argument("--specification")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    spec = load_specification(args.specification)
    values = json.loads(Path(args.values).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    ledger = Ledger()
    check_identities(values, spec, ledger)
    check_statements(values, spec, ledger)
    failures, warnings = ledger.failures(), ledger.warnings()
    synthetic = values.get("is_synthetic") is True
    report = {"schema": "dialdet-ledger-v1", "values": str(Path(args.values).resolve()), "is_synthetic": synthetic,
              "entries": ledger.entries, "identities_failed": len(failures), "warnings": len(warnings)}
    (output / "LEDGER.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# DIAL-Det value ledger", ""] + (["> " + SYNTHETIC_NOTE, ""] if synthetic else []) + ["| Kind | Check | Result | Detail |", "|---|---|---|---|"]
    lines += [f"| {e['kind']} | {e['name']} | {'pass' if e['ok'] else ('FAIL' if e['kind'] == 'identity' else 'WARN')} | {e['detail']} |"
              for e in ledger.entries]
    (output / "LEDGER.md").write_text("\n".join(lines) + "\n")
    for entry in ledger.entries:
        status = "pass" if entry["ok"] else ("FAIL" if entry["kind"] == "identity" else "WARN")
        print(f"[LEDGER] {status:4s} {entry['name']} {entry['detail']}", flush=True)
    if failures:
        print(f"[LEDGER] stopped: {len(failures)} identities or orderings failed", flush=True)
        return 1
    scalars = scalar_values(values, spec)
    write_macros(scalars, output / "values.tex", synthetic)
    (output / "values.json").write_text(json.dumps(scalars, indent=1, sort_keys=True) + "\n")
    write_blocks(values, spec, output / "data")
    tables = Path(args.values).resolve().parent / "TABLES.md"
    if tables.exists():
        (output / "TABLES.md").write_text(tables.read_text())
    if not args.no_figures:
        command = [sys.executable, str(ROOT / "docs" / "figures" / "make_figures.py"), "--values", str(Path(args.values).resolve()),
                   "--output", str((output / "figures").resolve())]
        subprocess.run(command, check=True)
    if synthetic:
        mark_synthetic(output)
    print(f"[LEDGER] {len(ledger.entries)} checks, {len(warnings)} warnings, {len(scalars)} values", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
