"""Replay two synthetic certificates and exhaustively check their rounded objectives."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from dialdet.certificate import check_certificate


def score(instance, selected):
    """Equation (3) on the integer grid, directly from sparse coefficients."""
    coverage = [0] * instance["n"]
    for i, u, value in instance["b"]:
        if i in selected:
            coverage[u] = max(coverage[u], value)
    penalty = sum(v for i, j, v in instance["c"] if i in selected and j in selected)
    return sum(instance["a"][i] for i in selected) + sum(coverage) - penalty


def verify(record):
    if not record["image_id"].lower().startswith(("synthetic:", "synthetic-")):
        raise ValueError("Expected a synthetic fixture")
    instance = record["instance"]
    n, k = instance["n"], record["budget"]
    if not 0 <= k <= n <= 12:
        raise ValueError("Fixture size outside the exhaustive check")
    checked = check_certificate(record)
    if not checked["valid"]:
        raise ValueError(checked["errors"])
    best = max(score(instance, set(s)) for size in range(k + 1)
               for s in combinations(range(n), size))
    chosen = set(record["selected"])
    if not (record["status"] == "rounded_optimum" and len(chosen) <= k
            and score(instance, chosen) == best == checked["lower_grid"] == checked["upper_grid"]):
        raise ValueError("Selection or rounded bounds disagree with exhaustive search")
    return sorted(chosen)


def main():
    hashes = json.loads((ROOT / "PACKAGE_SHA256.json").read_text())["sha256"]
    for k in (2, 10):
        path = HERE / "certificates" / f"synthetic_K{k}.json"
        data = path.read_bytes()
        if sha256(data).hexdigest() != hashes[path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"{path.name} checksum mismatch")
        record = json.loads(data)
        if record["budget"] != k:
            raise ValueError("Unexpected budget")
        chosen = verify(record)
        print(f"Synthetic K={k} | selected indices {chosen} | rounded optimum verified")


if __name__ == "__main__":
    main()
