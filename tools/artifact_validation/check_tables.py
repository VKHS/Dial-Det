"""Validate the shape and arithmetic of synthetic table exports."""
import json
import math
from pathlib import Path
from statistics import mean

SECTIONS = ("settings","table1","regression","table2","mechanisms","risk","diagnostics","clone","dense_groups")
SEEDS = [1,2,3,4,5]
BUDGETS = {"10","25","50","100","200"}

def check(path, complete=False):
    ref = json.loads((Path(__file__).resolve().parents[2] / "configs/tables.json").read_text())
    a = json.loads(Path(path).read_text(), parse_constant=reject_nonfinite)
    errors = []
    marked = any(a.get(name) is True for name in ("synthetic_only", "is_synthetic"))
    if not marked or a.get("schema") != "dialdet-table-values-v1" or not a.get("runs") or a.get("reference_only"):
        return ["expected a pipeline table export marked synthetic"]
    settings=a.get("settings") or []
    keys=[r.get("key") for r in settings]
    known={r["key"] for r in ref["settings"]}
    if not complete:
        if not keys or len(set(keys))!=len(keys) or not set(keys)<=known:
            errors.append("rehearsal needs known, distinct setting keys")
    elif len(keys)!=16 or set(keys)!=known:
        errors.append("expected 16 distinct setting keys")
    for r in settings:
        key=r.get("key")
        if r.get("seeds")!=SEEDS:
            errors.append(f"{key}: wrong seed list")
        if set(r.get("budgets",{}))!=BUDGETS:
            errors.append(f"{key}: incomplete budgets")
        for k,b in r.get("budgets",{}).items():
            for field in ("S_seeds","L_seeds"):
                v=b.get(field)
                if not isinstance(v,list) or len(v)!=5 or any(not isinstance(x,(float,int)) or not math.isfinite(x) for x in v):
                    errors.append(f"{key}/{k}: invalid {field}")
                elif not isinstance(b.get(field[0]),(float,int)) or abs(mean(v)-b[field[0]])>1e-7:
                    errors.append(f"{key}/{k}: seed mean mismatch for {field}")
            if all(isinstance(b.get(x),(float,int)) for x in ("S","L","delta")):
                delta=(b["S"]-b["L"])*(-1 if r.get("metric")=="MR-2" else 1)
                if abs(delta-b["delta"])>1e-7:
                    errors.append(f"{key}/{k}: delta mismatch")
            else:
                errors.append(f"{key}/{k}: missing metrics")
            if k in ("10","100"):
                untested= b.get("standard_error")==0
                for f in ("half_width","standard_error","p_value","holm_p"):
                    v=b.get(f)
                    if untested and v is None and f in ("p_value","holm_p"):
                        continue
                    if not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 or (f in ("p_value","holm_p") and v>1):
                        errors.append(f"{key}/{k}: invalid {f}")
            if k=="100":
                for f in ("r_S_seeds","r_L_seeds","misses_S_seeds","misses_L_seeds"):
                    if not isinstance(b.get(f),list) or len(b[f])!=5:
                        errors.append(f"{key}/{k}: missing {f}")
    if a.get("table1",{}).get("rows")!=settings:
        errors.append("table1 rows do not equal settings")
    if complete:
        for k in SECTIONS:
            if not a.get(k):
                errors.append("missing section "+k)
    return errors


def reject_nonfinite(value):
    raise ValueError(f"Nonfinite table value {value}")
