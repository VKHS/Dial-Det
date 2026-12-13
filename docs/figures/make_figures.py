#!/usr/bin/env python3
"""Regenerate the explanatory and result figures in docs/figures.

Method figures are computed, not drawn by hand: analytic panels evaluate the
closed forms and the executed objective of ``dialdet.objective``, and the
allocation panels run ``dialdet.solver.allocate`` on a seeded synthetic
instance. Result figures redraw values reported in the DIAL-Det paper and its
appendices; every table is transcribed once below (PAPER_*) and checked for
internal consistency before anything is drawn.

Run from the repository root (NumPy, SciPy, Matplotlib and Pillow):

    python docs/figures/make_figures.py            # every figure
    python docs/figures/make_figures.py fig07 fig08  # a subset
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

from dialdet.objective import (GRID_SCALE, admission_cutoff, build_objective,  # noqa: E402
                               exchange_boundary, isolated_pair_marginal, objective)
from dialdet.solver import allocate  # noqa: E402

OUT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# Style: one validated categorical order (teal, amber, violet, red), text inks,
# hairline grid. Colour is never the only carrier of meaning: every series is
# also labelled or keyed by marker/line style.
# ----------------------------------------------------------------------------
TEAL, AMBER, VIOLET, RED = "#00869e", "#d9821a", "#7048e8", "#cc3d3d"
GREY, GREY_D = "#8a949b", "#4d5961"
INK, INK2, GRID, AXIS = "#191919", "#5f6368", "#e7e7e7", "#c2c2c2"
TEAL_L, AMBER_L, VIOLET_L, RED_L, GREY_L = "#dcf0f3", "#fbeedd", "#ece7fd", "#f8e3e3", "#f2f4f5"
TEAL_M, AMBER_M, VIOLET_M = "#9fd2dc", "#f0c48f", "#c3b5f5"
DEFAULTS = dict(rho=.08, eta=.2, lam=1.25, p=2., theta=.05)

matplotlib.rcParams.update({
    "font.family": ["Inter", "Fira Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.labelsize": 9.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


# ----------------------------------------------------------------------------
# Values reported in the paper (P) and appendices (A). Transcribed verbatim.
# ----------------------------------------------------------------------------
# P, Table 1: (dataset, detector, one_to_one, r_N %, native, L, S, d100, half-width, holm100, d10, holm10)
PAPER_TABLE1 = [
    ("COCO", "YOLOv8n", False, 5.1, 37.25, 37.95, 38.36, .41, .25, True, .80, True),
    ("COCO", "YOLOv12-L", False, 4.3, 53.61, 54.12, 54.52, .40, .20, True, .72, True),
    ("COCO", "YOLO26s O2M", False, 4.6, 48.42, 48.88, 49.21, .33, .22, True, .68, True),
    ("COCO", "Faster R-CNN", False, 6.0, 40.05, 40.74, 41.39, .65, .29, True, 1.20, True),
    ("COCO", "Faster R-CNN, HP", False, 11.8, 33.05, 34.20, 35.60, 1.40, .60, True, 2.05, True),
    ("COCO", "D-FINE-L", True, 2.3, 53.78, 54.01, 54.25, .24, .26, False, .60, True),
    ("COCO", "DEIM-L", True, 2.4, 54.49, 54.72, 55.02, .30, .24, False, .49, True),
    ("COCO", "DEIMv2-S", True, 2.5, 50.71, 50.88, 51.10, .22, .31, False, .57, True),
    ("COCO", "DINO-R50", True, 2.6, 50.62, 50.83, 51.03, .20, .27, False, .53, True),
    ("COCO", "YOLO26s O2O", True, 1.9, 47.66, 47.77, 47.89, .12, .29, False, .42, True),
    ("CrowdHuman", "R50-FPN (focal)", False, 5.6, 86.90, 88.25, 89.20, .95, .40, True, 1.45, True),
    ("CrowdHuman", "R50-FPN, 8k", False, 6.2, 86.10, 87.70, 88.70, 1.00, .42, True, 1.55, True),
    ("CrowdHuman", "DINO-R50", True, 3.1, 92.18, 92.38, 92.77, .39, .33, False, .78, True),
    ("CrowdHuman", "CrowdDet", False, 3.6, 90.55, 90.69, 91.11, .42, .35, False, .89, True),
    ("CrowdHuman", "DDQ-DETR", True, 2.2, 93.65, 93.73, 93.98, .25, .32, False, .44, True),
    ("CityPersons", "R50-FPN", False, 5.4, 12.90, 11.62, 10.88, .74, .58, False, 1.20, True),
]
# P, Table 2: (evidence group, decoder, CH AP50 frozen, CH AP50 own, MR, JI, ms, COCO v8n, COCO FR)
PAPER_TABLE2 = [
    ("native", "Greedy NMS, tuned", 87.30, None, 42.35, 80.05, .55, 37.25, 40.12),
    ("native", "Soft-NMS", 88.20, 88.45, 41.85, 80.45, .90, 37.69, 40.63),
    ("native", "DIoU-NMS", 88.10, None, 41.90, 80.38, .75, 37.64, 40.38),
    ("native", "CP-Cluster", 88.35, 88.60, 41.60, 80.70, 2.20, 37.95, 40.74),
    ("own", "IoU-calibration", 88.30, 88.75, 41.75, 80.60, 1.25, 37.81, 40.59),
    ("own", "Seq2Seq-NMS", 88.50, None, 41.30, 80.90, 3.55, None, None),
    ("own", "ASA-NMS", 88.55, None, 41.25, 80.85, 2.55, 37.96, 40.81),
    ("own", "Appearance QUBO", 88.65, None, 41.15, 81.00, 3.80, 38.10, 40.94),
    ("ours", "Local rule L", 88.25, None, 41.30, 80.70, 2.25, 37.95, 40.74),
    ("ours", "ASA-NMS*", 88.70, None, 41.10, 81.05, 2.60, 38.02, 40.98),
    ("ours", "DPP-MAP*", 88.60, None, 41.35, 80.95, 3.35, 38.04, 40.90),
    ("ours", "DIAL-Det S", 89.20, 89.55, 40.20, 81.80, 3.65, 38.36, 41.39),
]
# A, Table F5 (budget sweep, CrowdHuman focal unless stated)
PAPER_F5 = {
    "K": [10, 25, 50, 100, 200],
    "binding": [83, 44, 15, 2.4, .3],
    "full": [75, 38, 12, 2, .2],
    "admissions": [.30, .55, .68, .76, .60],
    "replacements": [1.15, .73, .40, .11, .06],
    "replacement_share": [79, 57, 37, 13, 9],
    "refill": [68, 55, 38, 11, 6],
    "gain_crowdhuman_ap50": [1.45, 1.28, 1.12, .95, .70],
    "gain_coco_hp_ap": [2.05, 1.82, 1.62, 1.40, 1.02],
}
# A, Table F1 (risk audit): (label, n, mean, variance, U, target, audit)
PAPER_F1 = [
    ("Waste, all", 2000, .023, .0042, .037, .05, .023),
    ("Shortfall, all", 2000, .048, .0105, .066, .10, .046),
    ("Shortfall, HP", 400, .080, .0115, .145, None, .078),
]
# A, Table F2 (certificate shares on the audit split, %)
PAPER_F2_STATUS = [("rounded optimum", 78.0, "78.0%"), ("certified within gate", 20.8, "20.8%"),
                   ("uncertified, S returned", 1.16, "1.16%"), ("fallback to L", .04, ".04%")]
PAPER_F2_OTHER = {"exact_optimum_offline": 99.6, "miss_bound_nonvacuous": 91.8,
                  "miss_bound_mean": 2.9, "realized_misses_mean": .71, "uncertified_optimal": 61}
# A, Table F3 (stage latency, ms mean) and total statistics
PAPER_F3_STAGES = [("support", .21), ("encoder", 1.50), ("transfer", .07),
                   ("allocation", 1.55), ("checking", .32)]
PAPER_F3_TOTAL = {"mean": 3.65, "p99": 8.40, "max": 23.8, "above_8ms": 1.3,
                  "enumerated_candidates": 71, "enumerated_components": 97.6}
# A, Table F4 (identity diagnostics, % except log-mass error in nats)
PAPER_F4 = {
    "full": {"pair_recall": 97.8, "fragmentation": .6, "bridging": .6, "merges": 2.0, "splits": 1.7,
             "logmass_p50": .09, "logmass_p90": .28, "mass_robust": 96.2},
    "no_rescue": {"pair_recall": 94.1, "fragmentation": 1.9, "bridging": .6, "merges": 2.0, "splits": 1.8,
                  "logmass_p50": .10, "logmass_p90": .30, "mass_robust": 95.7},
    "no_transitivity": {"pair_recall": 97.8, "fragmentation": .6, "bridging": 1.4, "merges": 3.1, "splits": 1.6,
                        "logmass_p50": .09, "logmass_p90": .29, "mass_robust": 95.9},
    "no_mass_loss": {"pair_recall": 97.7, "fragmentation": .7, "bridging": .7, "merges": 2.1, "splits": 1.7,
                     "logmass_p50": .15, "logmass_p90": .40, "mass_robust": 88.0},
}
# P, Sec. 3 (focal R50-FPN, K=100)
PAPER_FACTORIAL = [("full objective F\nover quadratic Q", .35, .26),
                   ("Algorithm 1 search\nover greedy", .25, .22),
                   ("mass loss,\nunder F", .25, .18),
                   ("mass loss,\nunder Q", .02, .16),
                   ("interaction", .23, .23)]
PAPER_ORACLE = [("learned\nevidence", 1.68), ("oracle\nquality", 1.46), ("identity oracle\nin support", 1.11),
                ("identity\noracle", 1.01), ("both\noracles", .30), ("both +\nexact search", .26)]
PAPER_CLONE_B8 = [("unnormalized coverage", -.97), ("no mass loss", -.15), ("DIAL-Det", -.06)]
PAPER_P90_LOGMASS = {"with": .28, "without": .40}


def fmt(value, digits=2, sign=False):
    """Paper-style number: .85, -.97, 1.40 (no leading zero below one)."""
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace("0.", ".", 1) if abs(value) < 1 else text


def check_paper_values():
    """Fail loudly if a transcription is internally inconsistent."""
    assert all(row[10] > row[7] for row in PAPER_TABLE1)
    for row in PAPER_TABLE1:
        dataset, name, _, _, _, local, ours, d100 = row[:8]
        gain = (local - ours) if dataset == "CityPersons" else (ours - local)
        assert abs(round(gain, 2) - d100) < 1e-9, name
    assert sum(r[9] for r in PAPER_TABLE1) == 7 and all(r[11] for r in PAPER_TABLE1)
    one_to_one = [r[7] for r in PAPER_TABLE1 if r[0] == "COCO" and r[2]]
    assert abs(np.mean(one_to_one) - .22) < .005
    assert abs(sum(v for _, v in PAPER_F3_STAGES) - PAPER_F3_TOTAL["mean"]) < 1e-9
    assert abs(sum(v for _, v, _ in PAPER_F2_STATUS) - 100.0) < 1e-9
    for adm, rep, share in zip(PAPER_F5["admissions"], PAPER_F5["replacements"], PAPER_F5["replacement_share"]):
        assert round(100 * rep / (adm + rep)) == share
    for label, n, mean, var, bound, *_ in PAPER_F1:
        assert abs(round(bernstein(mean, var, n), 3) - bound) < 1e-9, label
    deltas = [a - b for (_, a), (_, b) in zip(PAPER_ORACLE[:-1], PAPER_ORACLE[1:])]
    assert np.allclose([1.68 - 1.46, 1.68 - 1.01, 1.68 - .30, .30 - .26, 1.68 - 1.11],
                       [.22, .67, 1.38, .04, .57]) and len(deltas) == 5
    ours = [r for r in PAPER_TABLE2 if r[1] == "DIAL-Det S"][0]
    assert abs(ours[2] - 88.70 - .50) < 1e-9 and abs(ours[2] - 88.65 - .55) < 1e-9


def bernstein(mean, variance, n, hypotheses=48, alpha=.05):
    """Equation (9): empirical-Bernstein bound with the union over J hypotheses."""
    h = math.log(2 * hypotheses / alpha)
    return mean + math.sqrt(2 * variance * h / n) + 7 * h / (3 * (n - 1))


def check_paper_examples():
    """The analytic values quoted in the paper, recomputed from dialdet.objective."""
    assert round(admission_cutoff(.9, .85)["affinity_cutoff"], 2) == .86
    assert round(admission_cutoff(.9, .10)["affinity_cutoff"], 2) == .40
    for qj, value in ((.1, .84), (.5, .56), (.7, .36)):
        assert round(exchange_boundary(.9, .85, qj)["affinity_boundary"], 2) == value
    q, r = fragmentation_instance(rescued=False)
    assert round(objective(q, r, [0, 2]), 2) == 2.00 and round(objective(q, r, [0, 4]), 2) == 1.94
    q, r = bridging_instance(.75)
    assert round(objective(q, r, [1]), 3) == .886 and round(objective(q, r, [0]), 3) == .865


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
MEASURED = False
SELECTED_POLICY = (.08, 1.25)
FEASIBLE = 17
REGRESSION = None


def claim(paper_text, measured_text):
    return measured_text if MEASURED else paper_text


def measured_settings_note():
    positive = all(r[7] > 0 and r[10] > 0 for r in PAPER_TABLE1)
    larger = all(r[10] > r[7] for r in PAPER_TABLE1)
    parts = ["◦ one-to-one detector."]
    parts.append("Every point estimate is positive." if positive else
                 f"{sum(r[7] > 0 and r[10] > 0 for r in PAPER_TABLE1)} of {len(PAPER_TABLE1)} settings have both estimates positive.")
    parts.append("Each $K$ = 10 gain exceeds the $K$ = 100 gain of its setting." if larger else
                 f"The $K$ = 10 gain exceeds the $K$ = 100 gain in {sum(r[10] > r[7] for r in PAPER_TABLE1)} of {len(PAPER_TABLE1)} settings.")
    return " ".join(parts)


def measured_regression_note():
    if not REGRESSION:
        return "open marker: one-to-one detector"
    low, high = REGRESSION["interval"]
    text_ = (f"open marker: one-to-one detector\n\nrecovered rate $r_L - r_S$ on $r_N$:\nslope {fmt(REGRESSION['slope'])} "
             f"[{fmt(low)}, {fmt(high)}], $r$ = {fmt(REGRESSION['pearson_r'])}")
    leave = REGRESSION.get("leave_out")
    if leave:
        text_ += f";\nfocal rate predicted at {fmt(leave['predicted'])}, observed {fmt(leave['observed'])}"
    return text_


def _extend_limits(fig):
    for ax in fig.axes:
        if not ax.axison:
            continue
        ax.relim(visible_only=True)
        box = ax.dataLim
        if not np.isfinite([box.x0, box.x1, box.y0, box.y1]).all():
            continue
        for get, set_, low, high, scale in ((ax.get_xlim, ax.set_xlim, box.x0, box.x1, ax.get_xscale()),
                                             (ax.get_ylim, ax.set_ylim, box.y0, box.y1, ax.get_yscale())):
            first, last = get()
            if first > last or (scale == "log" and low <= 0):
                continue
            pad = .04 * max(high - low, 1e-9)
            set_(min(first, low - pad if low < first else first), max(last, high + pad if high > last else last))


def save(fig, name):
    if MEASURED:
        _extend_limits(fig)
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[FIG] {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


def canvas(width, height, xmax, ymax):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def card(ax, x, y, w, h, fc="white", ec=AXIS, lw=1.0, r=1.0, z=1, ls="-", alpha=1.0):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                           lw=lw, zorder=z, linestyle=ls, alpha=alpha)
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, color=INK2, lw=1.4, style="-|>", ms=11, z=4, ls="-", rad=0.0, shrink=0):
    patch = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                            zorder=z, linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                            shrinkA=shrink, shrinkB=shrink)
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, size=9, color=INK, ha="left", va="center", weight="normal", z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)


def badge(ax, x, y, label, color=TEAL, r=1.15, size=8.5):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=7))
    text(ax, x, y - 0.03, label, size=size, color="white", ha="center", weight="bold", z=8)


def panel_title(ax, s):
    ax.set_title(s, loc="left")


def soft_axes(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis)
    if grid_axis == "y":
        ax.grid(False, axis="x")
    elif grid_axis == "x":
        ax.grid(False, axis="y")


# ----------------------------------------------------------------------------
# Instances used by the analytic figures
# ----------------------------------------------------------------------------
def fragmentation_instance(rescued):
    """Appendix Example C1: one person split into two ideal pairs, plus person b."""
    q = np.array([.9, .9, .9, .9, .85])
    r = np.eye(5)
    if rescued:
        r[:4, :4] = 1.0
    else:
        r[0, 1] = r[1, 0] = r[2, 3] = r[3, 2] = 1.0
    return q, r


def bridging_instance(link):
    """Appendix Example C2: candidate j between two objects i and k."""
    q = np.array([.80, .78, .80])
    r = np.eye(3)
    r[0, 1] = r[1, 0] = r[1, 2] = r[2, 1] = link
    return q, r


def exchange_gain(qi, qi_prime, qj, affinity):
    """F({i,j}) - F({i,i'}) on the executed objective (Proposition C2)."""
    q = np.array([qi, qi_prime, qj])
    r = np.eye(3)
    r[0, 1] = r[1, 0] = affinity
    obj = build_objective(q, r, DEFAULTS)
    return obj.float_value([0, 2]) - obj.float_value([0, 1])


def synthetic_allocation_instance(seed=3, link=.28, budget=7):
    """Seeded crowd-like instance with one component above the enumeration limit."""
    rng = np.random.default_rng(seed)

    def component(identities, per_identity):
        ident = np.repeat(np.arange(identities), per_identity)
        n = len(ident)
        r = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                if ident[i] == ident[j]:
                    value = np.clip(rng.normal(.86, .07), 0, 1)
                elif abs(ident[i] - ident[j]) == 1:
                    value = np.clip(rng.normal(link, .07), 0, 1)
                else:
                    value = 0.
                r[i, j] = r[j, i] = value
        q = np.clip(rng.normal(.68, .16, n), .12, .96)
        return q, r, ident

    parts = [component(5, 3), component(2, 2), component(1, 3)]
    n = sum(len(p[0]) for p in parts)
    q = np.concatenate([p[0] for p in parts])
    r = np.zeros((n, n))
    identity, group = [], []
    offset, base = 0, 0
    for index, (pq, pr, ident) in enumerate(parts):
        m = len(pq)
        r[offset:offset + m, offset:offset + m] = pr
        identity.extend((ident + base).tolist())
        group.extend([index] * m)
        offset += m
        base += int(ident.max()) + 1
    return q, r, np.array(identity), np.array(group), budget


# ----------------------------------------------------------------------------
# fig01: DIAL-Det at a glance
# ----------------------------------------------------------------------------
def _person(ax, x, y, scale=1.0, fc="#e4e8eb", ec="#cdd4d9"):
    ax.add_patch(Circle((x, y + 16.6 * scale), 1.55 * scale, fc=fc, ec=ec, lw=0.8, zorder=2))
    card(ax, x - 2.35 * scale, y + 1.6 * scale, 4.7 * scale, 13.6 * scale, fc=fc, ec=ec, lw=0.8,
         r=1.4 * scale, z=2)


def _box(ax, x, y, w, h, color=GREY_D, lw=1.15, ls="-", z=3, alpha=1.0):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=lw, ls=ls, zorder=z, alpha=alpha))


def fig01_overview():
    fig, ax = canvas(16, 5.8, 160, 58.0)
    cw, ch, y0, gap = 27.6, 46.0, 10.5, 4.55
    xs = [1.6 + i * (cw + gap) for i in range(5)]
    titles = ["Frozen candidates", "Support graph", "Evidence encoder", "Identity mass", "Checked allocation"]
    captions = [
        "The detector is frozen. Up to 500\ncandidates keep their ID, box, class,\nnative score and feature.",
        "Overlap edges: same class, IoU ≥ .25.\nRescue edges: 4 nearest appearance\nneighbours inside a centre gate.",
        "Two residual graph-attention layers,\none branch per edge type, a learned\ngate; heads give $q_i$ and $r_{ij}$.",
        "$d_u=\\sum_j r_{ju}^{\\,p}$ counts the boxes that\ndescribe $u$'s object; $\\mu_u=1/d_u$ gives\nevery identity total demand one.",
        "max $F(S)$ over $|S|\\leq K$: admit while\nslots remain, exchange once full;\nevery report carries a checked gap.",
    ]
    lift = 1.6
    for i, (x, title, caption) in enumerate(zip(xs, titles, captions)):
        accent = TEAL if i in (3, 4) else (GREY_D if i == 0 else INK2)
        head = GREY_L if i < 3 else TEAL_L
        card(ax, x, y0, cw, ch, fc="white", ec=AXIS, lw=1.0, r=1.6)
        card(ax, x, y0 + ch - 6.6, cw, 6.6, fc=head, ec="none", r=1.6, z=1.5)
        ax.add_patch(Rectangle((x + 0.05, y0 + ch - 6.6), cw - 0.1, 2.0, fc=head, ec="none", zorder=1.6))
        badge(ax, x + 3.0, y0 + ch - 3.3, str(i + 1), color=accent)
        text(ax, x + 5.4, y0 + ch - 3.3, title, size=10.5, weight="semibold")
        text(ax, x + 1.4, y0 + 5.9, caption, size=7.9, color=INK2, va="center", linespacing=1.45)
        if i < 4:
            arrow(ax, (x + cw + 0.45, y0 + 27), (x + cw + gap - 0.45, y0 + 27), color=INK2, lw=1.6, ms=13)
    sx, sy = xs[0] + 1.6, y0 + 13.0 + lift
    people = {"A": sx + 5.2, "B": sx + 12.4, "C": sx + 19.6}
    for px in people.values():
        _person(ax, px, sy, scale=1.0)
    a = people["A"]
    for dx, dy, w, h in ((-3.0, 0.9, 6.0, 19.6), (-2.4, 1.6, 5.4, 18.4), (-3.5, 0.5, 6.6, 20.4)):
        _box(ax, a + dx, sy + dy, w, h)
    _box(ax, people["B"] - 3.0, sy + 0.9, 6.0, 19.6)
    c = people["C"]
    _box(ax, c - 3.0, sy + 9.8, 6.0, 10.6)
    _box(ax, c - 2.7, sy + 0.6, 5.4, 8.6)
    text(ax, a, sy - 1.4, "3 boxes", size=7.5, color=INK2, ha="center")
    text(ax, people["B"], sy - 1.4, "1 box", size=7.5, color=INK2, ha="center")
    text(ax, c, sy - 1.4, "2 fragments", size=7.5, color=INK2, ha="center")
    gx, gy = xs[1] + 1.6, y0 + 13.0 + lift
    for px in (gx + 5.2, gx + 12.4, gx + 19.6):
        _person(ax, px, gy, fc="#f3f5f6", ec="#e3e7ea")
    nodes = {"a1": (gx + 3.4, gy + 12.6), "a2": (gx + 7.2, gy + 13.4), "a3": (gx + 5.0, gy + 8.4),
             "b": (gx + 12.4, gy + 10.8), "c1": (gx + 19.6, gy + 15.0), "c2": (gx + 19.6, gy + 4.8)}
    for u, v in (("a1", "a2"), ("a1", "a3"), ("a2", "a3")):
        ax.plot(*zip(nodes[u], nodes[v]), color=GREY_D, lw=1.6, zorder=3, solid_capstyle="round")
    ax.plot(*zip(nodes["c1"], nodes["c2"]), color=GREY_D, lw=1.6, ls=(0, (2.2, 1.6)), zorder=3)
    for (x, y) in nodes.values():
        ax.add_patch(Circle((x, y), 1.05, fc="white", ec=GREY_D, lw=1.4, zorder=4))
    ax.plot([gx + 0.6, gx + 3.4], [gy - 1.4, gy - 1.4], color=GREY_D, lw=1.6)
    text(ax, gx + 3.9, gy - 1.4, "overlap", size=7.5, color=INK2)
    ax.plot([gx + 11.8, gx + 14.6], [gy - 1.4, gy - 1.4], color=GREY_D, lw=1.6, ls=(0, (2.2, 1.6)))
    text(ax, gx + 15.1, gy - 1.4, "rescue", size=7.5, color=INK2)
    ex, ey = xs[2] + 1.6, y0 + 12.0 + lift
    card(ax, ex + 0.6, ey + 7.2, 24.0, 14.2, fc=GREY_L, ec=AXIS, lw=0.9, r=1.0, z=2)
    text(ax, ex + 23.9, ey + 20.3, "×2", size=8, color=INK2, ha="right", weight="semibold")
    card(ax, ex + 1.6, ey + 14.6, 10.4, 4.6, fc="white", ec=GREY_D, lw=1.0, r=0.6, z=3)
    card(ax, ex + 13.2, ey + 14.6, 10.4, 4.6, fc="white", ec=GREY_D, lw=1.0, r=0.6, z=3, ls=(0, (2, 1.3)))
    text(ax, ex + 6.8, ey + 16.9, "overlap\nattention", size=7.3, ha="center", linespacing=1.1)
    text(ax, ex + 18.4, ey + 16.9, "rescue\nattention", size=7.3, ha="center", linespacing=1.1)
    ax.add_patch(Circle((ex + 12.6, ey + 10.9), 1.5, fc="white", ec=GREY_D, lw=1.1, zorder=3))
    text(ax, ex + 12.6, ey + 10.9, "g", size=8.5, ha="center", style="italic")
    arrow(ax, (ex + 6.8, ey + 14.5), (ex + 11.2, ey + 11.6), lw=1.0, ms=8)
    arrow(ax, (ex + 18.4, ey + 14.5), (ex + 14.0, ey + 11.6), lw=1.0, ms=8)
    text(ax, ex + 14.6, ey + 8.6, "+ residual", size=7.0, color=INK2)
    for label, xx in (("quality  $q_i$", ex + 1.0), ("identity  $r_{ij}$", ex + 13.0)):
        card(ax, xx, ey + 0.6, 11.4, 4.4, fc="white", ec=TEAL, lw=1.2, r=0.6, z=3)
        text(ax, xx + 5.7, ey + 2.8, label, size=7.8, ha="center")
        arrow(ax, (ex + 12.6, ey + 9.3), (xx + 5.7, ey + 5.2), lw=1.0, ms=8)
    mx, my = xs[3] + 2.4, y0 + 13.6 + lift
    scale = 5.4
    blocks = (("A", 3, TEAL), ("B", 1, AMBER), ("C", 2, VIOLET))
    for k, (name, count, color) in enumerate(blocks):
        bx = mx + 1.6 + k * 8.0
        ax.add_patch(Rectangle((bx - 0.2, my), 4.6, count * scale, fill=False, ec=AXIS, lw=1.0,
                               ls=(0, (2, 1.5)), zorder=2))
        for seg in range(count):
            h = scale / count
            ax.add_patch(Rectangle((bx + 0.4, my + seg * h + 0.12), 3.4, h - 0.24, fc=color, ec="none", zorder=3))
        text(ax, bx + 2.1, my - 1.4, f"{name}: $d_u$={count}", size=7.6, ha="center", color=INK)
    ax.plot([mx + 0.6, mx + 23.4], [my + scale, my + scale], color=INK2, lw=0.9, ls=(0, (1, 1.2)), zorder=4)
    text(ax, mx + 13.2, my + scale + 1.1, "demand 1", size=7.3, color=INK2, ha="center")
    text(ax, mx + 23.4, my + 3 * scale - 0.6, "dashed: raw\ncoverage", size=7.3, color=INK2, ha="right",
         va="top", linespacing=1.15)
    ax0, ay = xs[4] + 2.0, y0 + 13.4 + lift
    text(ax, ax0 + 0.2, ay + 19.6, "report, $K$ = 3", size=7.8, color=INK2)
    for k, (name, color) in enumerate((("A", TEAL), ("B", AMBER), ("C", VIOLET))):
        sx0 = ax0 + k * 8.0
        card(ax, sx0, ay + 11.0, 7.0, 7.2, fc="white", ec=AXIS, lw=1.0, r=0.8, z=2)
        ax.add_patch(Rectangle((sx0 + 1.6, ay + 12.2), 3.8, 4.8, fill=False, ec=color, lw=2.0, zorder=3))
        text(ax, sx0 + 3.5, ay + 14.6, name, size=8, ha="center", color=INK, weight="semibold")
    text(ax, ax0 + 0.2, ay + 8.6, "one representative per identity", size=7.4, color=INK2)
    card(ax, ax0, ay + 0.6, 23.6, 6.0, fc=TEAL_L, ec=TEAL, lw=1.0, r=0.8, z=2)
    text(ax, ax0 + 11.8, ay + 4.7, "certificate", size=7.6, ha="center", weight="semibold")
    text(ax, ax0 + 11.8, ay + 2.4, "$g_F=B_\\delta-L_\\delta+2\\varepsilon_g$", size=8.2, ha="center")
    card(ax, 1.6, 1.2, 156.8, 6.6, fc=GREY_L, ec="none", r=1.4)
    text(ax, 80, 4.5, "$K$ enters the allocator only: evidence $(q, r, d)$ is computed once and reused for every budget.   "
         "Labels train the encoder and audit the report.   Reported boxes keep their native coordinates and scores.",
         size=8.6, color=INK, ha="center")
    save(fig, "fig01_overview")


# ----------------------------------------------------------------------------
# fig02: the miss ledger and the two budget regimes
# ----------------------------------------------------------------------------
def fig02_regimes():
    fig, ax = canvas(16, 4.9, 160, 49)
    top = 47.0
    text(ax, 1.5, top, "(a)  Where every miss goes: Eq. (1)", size=10.5, weight="semibold")
    x0, y, h = 3.0, 30.0, 7.0
    segments = [("$C_{ev}$", "matched by\nthe evaluator", 14.0, TEAL, "white"),
                ("$C-C_{ev}$", "evaluator\nassignment", 6.0, GREY, "white"),
                ("$Q-C$", "allocation\nshortfall", 9.0, AMBER, "white"),
                ("$(H-K)_+$", "capacity\nloss", 6.0, VIOLET_M, INK),
                ("$|G|-H$", "candidate\nabsence", 6.0, RED_L, INK)]
    owners = ["", "evaluator", "decoder", "budget $K$", "detector"]
    scale = 1.18
    x = x0
    ticks = []
    for (label, desc, width, color, ink), owner in zip(segments, owners):
        w = width * scale
        ax.add_patch(Rectangle((x + 0.15, y), w - 0.3, h, fc=color, ec="none", zorder=2))
        text(ax, x + w / 2, y + h / 2, label, size=8.4, ha="center", color=ink, weight="semibold")
        text(ax, x + w / 2, y - 4.4, desc, size=7.6, ha="center", color=INK2, va="center", linespacing=1.1)
        if owner:
            text(ax, x + w / 2, y + h + 2.0, owner, size=7.6, ha="center", color=INK2, style="italic")
        x += w
        ticks.append(x)
    for value in ticks[:4]:
        ax.plot([value, value], [y - 0.6, y + h + 0.6], color=INK, lw=0.8, zorder=3)
    ax.annotate("", xy=(x0, y - 9.4), xytext=(ticks[-1], y - 9.4),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
    text(ax, (x0 + ticks[-1]) / 2, y - 11.4, "all non-ignored objects $|G|$", size=7.8, ha="center", color=INK2)
    text(ax, x0, 11.0, "$|G|-C_{ev}=(|G|-H)+(H-K)_+ +(Q-C)+(C-C_{ev})$", size=9.6, color=INK)
    text(ax, x0, 7.2, "The decoder of a frozen pool controls $Q-C$ directly. $H$, $Q$ and $C$ are\n"
         "maximum class-consistent matchings at the evaluator's IoU; widths are schematic.",
         size=7.8, color=INK2, va="top", linespacing=1.35)
    bx = 58.0
    text(ax, bx, top, "(b)  Slots remain: admit only distinct instances", size=10.5, weight="semibold")
    slot_w, slot_h, sy = 7.0, 8.4, 31.0
    for k, filled in enumerate((True, True, True, False, False)):
        sx = bx + 1.0 + k * (slot_w + 1.0)
        card(ax, sx, sy, slot_w, slot_h, fc=TEAL_L if filled else "white", ec=TEAL if filled else AXIS, lw=1.0,
             r=0.7, ls="-" if filled else (0, (2, 1.5)), z=2)
        if filled:
            ax.add_patch(Rectangle((sx + 2.0, sy + 1.6), 3.0, 5.2, fill=False, ec=TEAL, lw=1.8, zorder=3))
    text(ax, bx + 1.0, sy + slot_h + 2.4, "$|S|=3<K=5$", size=8.2, color=INK2)
    cx, cy = bx + 7.0, 12.5
    ax.add_patch(Rectangle((cx, cy), 6.2, 11.0, fill=False, ec=TEAL, lw=1.8, zorder=3))
    ax.add_patch(Rectangle((cx + 1.8, cy - 0.8), 6.4, 11.4, fill=False, ec=GREY_D, lw=1.5, ls=(0, (2, 1.3)),
                           zorder=3))
    text(ax, cx, cy + 12.4, "kept $i$", size=7.8, color=INK)
    text(ax, cx + 8.8, cy - 0.2, "candidate $j$", size=7.8, color=INK)
    arrow(ax, (cx + 9.2, cy + 9.6), (bx + 27.6, sy - 0.6), color=INK2, lw=1.1, ms=9, rad=-0.2)
    text(ax, bx + 21.5, 20.5, "admit $j$ iff  $r_{ij}<\\bar r(q_j)$", size=9.0, color=INK)
    text(ax, bx + 21.5, 15.6, "Prop. 2a: the cut-off rises\nwith the candidate's quality", size=7.6,
         color=INK2, linespacing=1.3)
    text(ax, bx + 1.0, 7.2, "A near-duplicate takes a free slot only when it\nrepresents a distinct object.",
         size=7.8, color=INK2, va="top", linespacing=1.35)
    cx0 = 110.0
    text(ax, cx0, top, "(c)  Report full: exchange duplicates", size=10.5, weight="semibold")
    colors = [TEAL, TEAL, GREY, TEAL, TEAL]
    for k, color in enumerate(colors):
        sx = cx0 + 1.0 + k * (slot_w + 1.0)
        card(ax, sx, sy, slot_w, slot_h, fc=TEAL_L if color == TEAL else GREY_L, ec=color, lw=1.0, r=0.7, z=2)
        ax.add_patch(Rectangle((sx + 2.0, sy + 1.6), 3.0, 5.2, fill=False, ec=color, lw=1.8, zorder=3,
                               ls="-" if color == TEAL else (0, (2, 1.2))))
    dup_x = cx0 + 1.0 + 2 * (slot_w + 1.0) + slot_w / 2
    text(ax, dup_x, sy + slot_h + 2.4, "duplicate", size=7.8, ha="center", color=INK2)
    text(ax, cx0 + 1.0, sy + slot_h + 2.4, "$|S|=K=Q$", size=8.2, color=INK2)
    ox, oy = cx0 + 31.0, 11.5
    card(ax, ox, oy, 12.0, 11.6, fc=AMBER_L, ec=AMBER, lw=1.0, r=0.8, z=2)
    ax.add_patch(Rectangle((ox + 4.1, oy + 2.4), 3.8, 6.6, fill=False, ec=AMBER, lw=1.8, zorder=3))
    text(ax, ox + 6.0, oy + 13.3, "unreported object", size=7.8, ha="center", color=INK)
    arrow(ax, (dup_x, sy - 0.6), (ox - 0.3, oy + 8.5), color=INK2, lw=1.2, ms=10, style="<|-|>", rad=0.25)
    text(ax, cx0 + 4.0, 18.6, "swap: $C\\to C+1$", size=9.0, color=INK)
    text(ax, cx0 + 4.0, 14.2, "Lemma C1: on a full report\n$Q-C=|S|-C$", size=7.6, color=INK2, linespacing=1.3)
    text(ax, cx0 + 1.0, 7.2, "Each retained duplicate costs exactly one attainable\nobject; Prop. 2b gives the swap boundary.",
         size=7.8, color=INK2, va="top", linespacing=1.35)
    save(fig, "fig02_budget_regimes")


# ----------------------------------------------------------------------------
# fig03: identity mass
# ----------------------------------------------------------------------------
def fig03_identity_mass():
    fig = plt.figure(figsize=(15.5, 4.5))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.15, 1.0], wspace=0.34)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 30)
    ax.set_ylim(-3.5, 22)
    ax.axis("off")
    ax.set_title("(a)  Coverage of two identities", loc="left")
    q, eta = .9, .2
    groups = [("unnormalized, $\\mu\\equiv1$", 1.2, [(3, TEAL, 1.0), (1, AMBER, 1.0)]),
              ("normalized, $\\mu_u=1/d_u$", 16.2, [(3, TEAL, 1 / 3), (1, AMBER, 1.0)])]
    unit = 4.4
    for title, gx, bars in groups:
        text(ax, gx, 20.8, title, size=8.8, color=INK, weight="semibold")
        for k, (count, color, mu) in enumerate(bars):
            bx = gx + 1.4 + k * 6.4
            for seg in range(count):
                hh = unit * mu
                ax.add_patch(Rectangle((bx, 2.6 + seg * hh + 0.1), 4.4, hh - 0.2, fc=color, ec="none"))
            total = count * mu
            text(ax, bx + 2.2, 2.6 + count * unit * mu + 1.0, f"{total:g}$\\,\\eta q$", size=8.4, ha="center")
            text(ax, bx + 2.2, 1.2, ["A", "B"][k] + f": {count} box" + ("es" if count > 1 else ""), size=7.8,
                 ha="center", color=INK2)
    ax.plot([0.6, 29.6], [2.6, 2.6], color=AXIS, lw=0.9)
    text(ax, 0.6, -1.4, "A was detected three times. Raw coverage values it three times as much\n"
         "as B; dividing each demand unit by its identity mass restores equal value.",
         size=7.6, color=INK2, va="center", linespacing=1.3)
    ax = fig.add_subplot(grid[1])
    b = np.arange(1, 9)
    ax.plot(b, b.astype(float), color=RED, marker="o", ms=5, lw=2, label="unnormalized coverage")
    for eps, alpha in ((PAPER_P90_LOGMASS["without"], .12), (PAPER_P90_LOGMASS["with"], .26)):
        ax.fill_between([0.6, 8.4], math.exp(-eps), math.exp(eps), color=TEAL, alpha=alpha, lw=0)
    ax.plot(b, np.ones_like(b, dtype=float), color=TEAL, marker="o", ms=5, lw=2, label="mass-normalized coverage")
    ax.set_yscale("log", base=2)
    ax.set_yticks([.5, 1, 2, 4, 8], [".5", "1", "2", "4", "8"])
    ax.set_ylim(.42, 11)
    ax.set_xlim(0.6, 8.4)
    ax.set_xlabel("boxes describing one object, $b$")
    ax.set_ylabel("value of the object, in units of $\\eta q$")
    ax.set_title("(b)  Normalized value is blind to duplicates", loc="left")
    ax.legend(loc="upper left")
    ax.annotate(f"$|e_u|\\leq${fmt(PAPER_P90_LOGMASS['with'])} with $\\mathcal{{L}}_m$ (p90)", xy=(6.2, math.exp(.28)),
                xytext=(5.0, 2.05), fontsize=7.6, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate(f"$|e_u|\\leq${fmt(PAPER_P90_LOGMASS['without'])} without $\\mathcal{{L}}_m$ (p90)", xy=(7.4, math.exp(-.40)),
                xytext=(4.4, .52), fontsize=7.6, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    soft_axes(ax, "y")
    ax = fig.add_subplot(grid[2])
    labels = [name for name, _ in PAPER_CLONE_B8]
    values = [v for _, v in PAPER_CLONE_B8]
    colors = [RED, AMBER, TEAL]
    ypos = np.arange(len(labels))[::-1]
    ax.barh(ypos, values, height=0.36, color=colors)
    for yv, v in zip(ypos, values):
        ax.text(v - 0.02, yv, fmt(v, sign=False), va="center", ha="right", fontsize=8.5, color=INK)
    ax.set_yticks(ypos, labels)
    ax.set_xlim(-1.2, 0.05)
    ax.set_ylim(-0.6, 2.6)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_xlabel("$\\Delta$AP$_{50}$ with $b=8$ copies of one identity")
    ax.set_title("(c)  Clone test, measured (App. E.6)", loc="left")
    soft_axes(ax, "x")
    ax.text(0.0, -0.17, "Identical copies leave $H$, $Q$ and the evaluator unchanged,\nso every drop is allocation error.",
            transform=ax.transAxes, fontsize=7.4, color=INK2, va="top", linespacing=1.3)
    save(fig, "fig03_identity_mass")


# ----------------------------------------------------------------------------
# fig04: evidence encoder architecture
# ----------------------------------------------------------------------------
def fig04_encoder():
    fig, ax = canvas(16, 6.3, 160, 63)
    text(ax, 1.5, 61.2, "Evidence encoder: frozen candidates in, calibrated quality and identity out "
         "(Sec. 2, App. B; dialdet/evidence.py)", size=10.5, weight="semibold")
    ix = 1.5
    inputs = [("appearance $f_i$", "RoIAlign or query feature\nLinear + GELU → 128", 50.0),
              ("box geometry", "4 normalized coordinates", 42.5),
              ("native score", "1 value, never modified", 35.5),
              ("class", "16-channel embedding", 28.5)]
    for title, sub, y in inputs:
        card(ax, ix, y, 22.0, 6.0, fc=GREY_L, ec=AXIS, lw=0.9, r=0.8)
        text(ax, ix + 1.2, y + 4.1, title, size=8.6, weight="semibold")
        text(ax, ix + 1.2, y + 1.7, sub, size=7.2, color=INK2, linespacing=1.15)
        arrow(ax, (ix + 22.2, y + 3.0), (27.8, 40.0), lw=1.0, ms=8)
    card(ax, 28.0, 36.0, 9.6, 8.0, fc="white", ec=GREY_D, lw=1.1, r=0.8)
    text(ax, 32.8, 41.1, "concat", size=8.2, ha="center")
    text(ax, 32.8, 38.5, "Linear\n→ $h^0$", size=7.6, ha="center", color=INK2, linespacing=1.1)
    card(ax, 1.5, 6.0, 36.1, 18.5, fc="white", ec=AXIS, lw=0.9, r=1.0)
    text(ax, 2.8, 22.2, "Support graph $E=E_o\\cup E_r$ (+ self-edges)", size=8.8, weight="semibold")
    text(ax, 2.8, 18.3, "overlap $E_o$: same class, IoU ≥ .25", size=8.0)
    text(ax, 2.8, 14.8, "rescue $E_r$: top-4 cosine neighbours of the\nfrozen feature with centre gate $D_{ij}\\leq2$",
         size=8.0, linespacing=1.3)
    text(ax, 2.8, 9.0, "$D_{ij}=\\|c_i-c_j\\|_2\\,/\\,\\max(\\epsilon,\\frac{1}{2}[\\mathrm{diag}_i+\\mathrm{diag}_j])$",
         size=8.0, color=INK2)
    arrow(ax, (37.8, 15.0), (42.6, 26.0), lw=1.0, ms=8, rad=0.15)
    lx, ly, lw_, lh = 42.8, 6.0, 55.0, 51.0
    card(ax, lx, ly, lw_, lh, fc=GREY_L, ec=AXIS, lw=1.0, r=1.2)
    text(ax, lx + 1.4, ly + lh - 2.6, "Two-branch residual layer  (× 2, hidden width 160)", size=9.0,
         weight="semibold")
    arrow(ax, (37.8, 40.0), (lx + 5.6, 40.0), lw=1.2, ms=10)
    text(ax, lx + 1.0, 42.0, "$h^\\ell$", size=9.0)
    for k, (name, edges, style) in enumerate((("overlap branch", "$E_o$", "-"),
                                              ("rescue branch", "$E_r$", (0, (2.2, 1.4))))):
        bx, by = lx + 6.0 + k * 24.0, 34.0
        card(ax, bx, by, 21.0, 12.4, fc="white", ec=GREY_D, lw=1.1, r=0.8, ls=style)
        text(ax, bx + 10.5, by + 10.0, name, size=8.6, ha="center", weight="semibold")
        text(ax, bx + 10.5, by + 6.4, f"4-head graph attention on {edges}", size=7.6, ha="center")
        text(ax, bx + 10.5, by + 3.2, "$\\alpha_{ij}=\\mathrm{softmax}_j\\,a^{\\top}\\phi(W[h_i\\|h_j\\|\\psi_{ij}])$",
             size=7.4, ha="center", color=INK2)
    ax.plot([lx + 4.2, lx + 4.2, lx + 30.0, lx + 30.0], [40.0, 48.6, 48.6, 46.6], color=INK2, lw=1.0, zorder=3)
    arrow(ax, (lx + 30.0, 47.2), (lx + 30.0, 46.5), lw=1.0, ms=8)
    gate_x, gate_y = lx + 27.5, 24.0
    ax.add_patch(Circle((gate_x, gate_y), 2.6, fc="white", ec=TEAL, lw=1.6, zorder=4))
    text(ax, gate_x, gate_y, "$g$", size=11, ha="center")
    arrow(ax, (lx + 16.5, 33.8), (gate_x - 1.8, gate_y + 2.0), lw=1.0, ms=8)
    arrow(ax, (lx + 40.5, 33.8), (gate_x + 1.8, gate_y + 2.0), lw=1.0, ms=8)
    text(ax, lx + 15.0, 28.8, "$m^{o}_i$", size=8.6)
    text(ax, lx + 38.0, 28.8, "$m^{r}_i$", size=8.6)
    text(ax, gate_x + 3.6, gate_y + 1.4, "$g_i=\\sigma(v^{\\top}[h_i\\|m^o_i\\|m^r_i\\|$", size=7.8, color=INK)
    text(ax, gate_x + 5.2, gate_y - 1.4, "$\\log(1+|E_o(i)|)\\|\\log(1+|E_r(i)|)])$", size=7.8, color=INK)
    text(ax, lx + 1.6, gate_y - 0.2, "the gate weighs\nthe evidence each\nbranch provides", size=7.2, color=INK2,
         linespacing=1.2)
    card(ax, lx + 8.0, 10.2, 39.0, 6.6, fc="white", ec=GREY_D, lw=1.1, r=0.8)
    text(ax, lx + 27.5, 13.5, "$h^{\\ell+1}_i=h^\\ell_i+W\\,\\mathrm{GELU}(\\mathrm{LN}[g_i m^o_i+(1-g_i)\\,m^r_i])$",
         size=8.2, ha="center")
    arrow(ax, (gate_x, gate_y - 2.8), (gate_x, 17.0), lw=1.0, ms=8)
    hx = 101.5
    card(ax, hx, 40.0, 56.5, 17.0, fc="white", ec=TEAL, lw=1.2, r=1.0)
    text(ax, hx + 1.4, 54.6, "Quality head", size=9.0, weight="semibold")
    text(ax, hx + 1.4, 50.6, "MLP → 10 nested probabilities $p_{it}$ at IoU $t$ = .50, .55, …, .95;", size=7.9)
    text(ax, hx + 1.4, 47.4, "non-negative logit decrements keep $p_{it}$ non-increasing in $t$", size=7.9,
         color=INK2)
    text(ax, hx + 1.4, 43.4, "$q_i=\\frac{1}{10}\\sum_t p_{it}$ (COCO AP)   or   $q_i=p_{i,\\,0.5}$ (AP$_{50}$, MR$^{-2}$)",
         size=8.2)
    card(ax, hx, 18.0, 56.5, 19.5, fc="white", ec=TEAL, lw=1.2, r=1.0)
    text(ax, hx + 1.4, 35.1, "Identity head (symmetric)", size=9.0, weight="semibold")
    text(ax, hx + 1.4, 31.2, "pair feature $[\\,|h_i-h_j|,\\;h_i\\odot h_j,\\;\\psi^{sym}_{ij}\\,]$ → MLP → logit", size=7.9)
    text(ax, hx + 1.4, 27.6, "temperature fitted on development, then $\\sigma$:", size=7.9, color=INK2)
    text(ax, hx + 1.4, 23.8, "$r_{ij}\\in[0,1]$,  $r_{ii}=1$,  $r_{ij}=0$ off the support", size=8.2)
    text(ax, hx + 1.4, 20.2, "probability that $i$ and $j$ describe the same object", size=7.6, color=INK2)
    card(ax, hx, 6.0, 56.5, 8.6, fc=TEAL_L, ec=TEAL, lw=1.2, r=1.0)
    text(ax, hx + 1.4, 10.3, "identity mass  $d_u=\\sum_j r_{ju}^{\\,p}$  (unthresholded, fixed during search)",
         size=8.6, weight="semibold")
    arrow(ax, (lx + lw_ + 0.2, 44.0), (hx - 0.2, 48.0), lw=1.2, ms=10)
    arrow(ax, (lx + lw_ + 0.2, 29.0), (hx - 0.2, 27.0), lw=1.2, ms=10)
    arrow(ax, (hx + 28.0, 17.8), (hx + 28.0, 14.8), lw=1.0, ms=8)
    card(ax, 1.5, 0.2, 156.5, 4.6, fc=GREY_L, ec="none", r=1.0)
    text(ax, 3.0, 2.5, "Training:  $\\mathcal{L}=\\mathcal{L}_q+\\mathcal{L}_{pair}+0.1\\,\\mathcal{L}_m+0.05\\,\\mathcal{L}_t$,   "
         "$\\mathcal{L}_m=\\frac{1}{N}\\sum_u(\\log d_u-\\log d^\\star_u)^2$,   "
         "$\\mathcal{L}_t=\\langle[r_{ij}+r_{jk}-1-r_{ik}]_+^2\\rangle$ over support wedges   ·   "
         "AdamW 3e-4, 30 epochs, 5 seeds   ·   the encoder never sees $K$", size=8.0)
    save(fig, "fig04_evidence_encoder")


# ----------------------------------------------------------------------------
# fig05: the two support branches on real geometry
# ----------------------------------------------------------------------------
def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x1 - x0) * max(0., y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area


def _gate(a, b):
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
    cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    da = math.hypot(a[2] - a[0], a[3] - a[1])
    db = math.hypot(b[2] - b[0], b[3] - b[1])
    return float(np.linalg.norm(ca - cb) / max(1e-6, .5 * (da + db)))


def fig05_support():
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6), gridspec_kw=dict(wspace=0.10, width_ratios=[1, 1.15]))
    ax = axes[0]
    boxes = {"i": (10, 8, 26, 50), "j": (14, 6, 30, 49), "k": (27, 9, 43, 52)}
    for name, (x0, y0, x1, y1) in boxes.items():
        color = TEAL if name in "ij" else AMBER
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=2.0))
    ax.text(10.2, 51.0, "$i$", fontsize=11, color=INK)
    ax.text(28.8, 2.0, "$j$", fontsize=11, color=INK)
    ax.text(43.6, 50.0, "$k$", fontsize=11, color=INK)
    iou_ij, iou_jk = _iou(boxes["i"], boxes["j"]), _iou(boxes["j"], boxes["k"])
    ax.set_title("(a)  Overlap branch $E_o$: same class and IoU ≥ .25", loc="left")
    ax.text(50, 41, f"IoU($i,j$) = {fmt(iou_ij)}  → overlap edge", fontsize=9, color=INK)
    ax.text(50, 35, f"IoU($j,k$) = {fmt(iou_jk)}  → no overlap edge", fontsize=9, color=INK)
    ax.text(50, 26, "Overlap alone cannot link boxes of one person\nthat barely intersect, and it links distinct\n"
            "people who overlap: the identity head\nscores every support edge.", fontsize=8.2, color=INK2,
            va="top", linespacing=1.35)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.set_aspect("equal")
    ax.axis("off")
    ax = axes[1]
    w_, h_ = 8.0, 13.0
    centres = {"upper": (20.0, 35.0), "lower": (20.0, 21.0), "far": (55.0, 30.0)}
    boxes = {k: (c[0] - w_ / 2, c[1] - h_ / 2, c[0] + w_ / 2, c[1] + h_ / 2) for k, c in centres.items()}
    radius = 2.0 * math.hypot(w_, h_)
    ax.add_patch(Circle(centres["upper"], radius, fc=VIOLET_L, ec=VIOLET, lw=1.0, ls=(0, (3, 2)), alpha=0.6, zorder=0))
    for name, box in boxes.items():
        color = VIOLET if name != "far" else GREY
        ls = "-" if name != "far" else (0, (2, 1.5))
        ax.add_patch(Rectangle(box[:2], w_, h_, fill=False, ec=color, lw=2.0, ls=ls, zorder=3))
    ax.plot(*zip(centres["upper"], centres["lower"]), color=INK, lw=1.4, ls=(0, (2.2, 1.6)), zorder=4)
    for c in (centres["upper"], centres["lower"]):
        ax.add_patch(Circle(c, 0.55, fc=INK, ec="white", lw=0.8, zorder=5))
    g_ul, g_uf = _gate(boxes["upper"], boxes["lower"]), _gate(boxes["upper"], boxes["far"])
    assert g_ul <= 2 < g_uf and _iou(boxes["upper"], boxes["lower"]) == 0.0
    ax.text(24.8, 40.4, "upper", fontsize=8.2, color=INK2)
    ax.text(24.8, 15.8, "lower", fontsize=8.2, color=INK2)
    ax.text(59.8, 35.6, "far", fontsize=8.2, color=INK2)
    ax.set_title("(b)  Rescue branch $E_r$: appearance neighbours inside the gate", loc="left")
    ax.text(70, 52, f"upper–lower: IoU = 0, $D$ = {fmt(g_ul)} ≤ 2\n→ eligible rescue pair", fontsize=9, color=INK,
            linespacing=1.35, va="top")
    ax.text(70, 39, f"upper–far: $D$ = {fmt(g_uf)} > 2\n→ outside the gate", fontsize=9, color=INK, linespacing=1.35,
            va="top")
    ax.text(70, 26, "Among eligible pairs, each box keeps its\n4 nearest cosine neighbours of the frozen\n"
            "feature. Shaded: $D\\leq2$ around the upper\nbox (equal box sizes).", fontsize=7.8, color=INK2,
            linespacing=1.3, va="top")
    ax.set_xlim(-12, 112)
    ax.set_ylim(2, 68)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig05_support_graph")


# ----------------------------------------------------------------------------
# fig06: anatomy of the objective and of a marginal decision
# ----------------------------------------------------------------------------
def _marginal_parts(qi, qj, r, outside_mass=0.):
    p = DEFAULTS
    x = r ** p["p"]
    z = x if x >= p["theta"] else 0.
    unary = qj - p["rho"]
    coverage = p["eta"] * max(qj - qi * z, 0.) / (1. + outside_mass + x)
    penalty = p["lam"] * qj * z
    total = unary + coverage - penalty
    assert abs(total - isolated_pair_marginal(qi, qj, r, outside_mass=outside_mass)) < 1e-12
    return unary, coverage, penalty, total


def fig06_objective():
    fig = plt.figure(figsize=(15.5, 5.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.16)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    ax.set_title("(a)  One objective, three terms (Eq. 3)", loc="left")
    text(ax, 1, 54, "$\\max_{|S|\\leq K}\\;F(S)$  =", size=13)
    terms = [("$\\sum_{i\\in S}(q_i-\\rho)$", "quality minus a price\nper reported box", "modular", AMBER_L, AMBER, 1.0),
             ("$+\\;\\eta\\sum_u \\mu_u\\,m_u(S)$", "mass-normalized coverage\nof every demand unit",
              "monotone submodular", TEAL_L, TEAL, 34.0),
             ("$-\\;\\lambda\\sum_{\\{i,j\\}\\subseteq S} w_{ij}$", "soft redundancy cost;\nno hard conflict rows",
              "supermodular", RED_L, RED, 67.0)]
    for formula, meaning, kind, fc, ec, x in terms:
        card(ax, x, 33.5, 31.0, 13.0, fc=fc, ec=ec, lw=1.2, r=1.2)
        text(ax, x + 15.5, 40.0, formula, size=12.5, ha="center")
        text(ax, x + 15.5, 27.2, meaning, size=8.4, ha="center", color=INK, linespacing=1.3)
        text(ax, x + 15.5, 21.5, kind, size=8.0, ha="center", color=INK2, style="italic")
    text(ax, 1, 14.4, "$s=r^{\\,p}$,  $\\tilde r=s\\,\\mathbf{1}[s\\geq\\theta]$,  $d_u=\\sum_j s_{ju}$,  $\\mu_u=1/d_u$,  "
         "$m_u(S)=\\max_{i\\in S} q_i\\tilde r_{iu}$,  $w_{ij}=\\tilde r_{ij}\\min(q_i,q_j)$", size=9.0)
    text(ax, 1, 9.2, "Deployed $(\\rho,\\eta,\\lambda,p,\\theta)$ = (.08, .2, 1.25, 2, .05), fixed for all sixteen settings.",
         size=8.6, color=INK2)
    text(ax, 1, 4.4, "$F$ is submodular, can be negative ($F(\\varnothing)=0$) and has a cubic multilinear term, so no "
         "QUBO without\nauxiliary variables represents it (Lemma C2). Ideal blocks: "
         "$F(S)=(1+\\eta)\\,\\mathbb{E}[C(S)]-\\rho|S|$ (Prop. 1a).", size=8.2, color=INK2, va="center",
         linespacing=1.35)
    ax = fig.add_subplot(grid[1])
    cases = [("near-duplicate\n$q_j$ = .85, $r_{ij}$ = .90", .9, .85, .90),
             ("overlapping neighbour\n$q_j$ = .85, $r_{ij}$ = .70", .9, .85, .70),
             ("weak candidate\n$q_j$ = .10, $r_{ij}$ = .45", .9, .10, .45),
             ("distinct neighbour\n$q_j$ = .85, $r_{ij}$ = .10", .9, .85, .10)]
    width = 0.15
    for k, (label, qi, qj, r) in enumerate(cases):
        unary, coverage, penalty, total = _marginal_parts(qi, qj, r)
        levels = [(0, unary, AMBER), (unary, unary + coverage, TEAL), (unary + coverage, total, RED)]
        for m, (lo, hi, color) in enumerate(levels):
            ax.bar(k - 0.33 + m * (width + 0.02), hi - lo, bottom=lo, width=width, color=color, align="edge")
        xt = k - 0.33 + 3 * (width + 0.02)
        ax.bar(xt, total, width=width, color=INK if total > 0 else GREY, align="edge")
        ax.text(xt + width / 2, total + (0.035 if total >= 0 else -0.035), fmt(total, sign=True), ha="center",
                va="bottom" if total >= 0 else "top", fontsize=8.3, color=INK, weight="semibold")
        verdict = "admit" if total > 0 else "reject"
        ax.text(k, -0.33, verdict, ha="center", fontsize=8.6, color=INK, style="italic")
    ax.axhline(0, color=INK2, lw=0.9)
    ax.set_xticks(range(len(cases)), [c[0] for c in cases], fontsize=7.8)
    ax.set_ylim(-0.42, 1.2)
    ax.set_xlim(-0.48, 3.48)
    ax.set_ylabel("marginal gain $D_j(\\{i\\})$")
    ax.set_title("(b)  Eq. 6 next to a kept box of quality .9", loc="left")
    handles = [Patch(color=AMBER, label="$q_j-\\rho$"), Patch(color=TEAL, label="+ coverage gain"),
               Patch(color=RED, label="− redundancy $\\lambda w_{ij}$"), Patch(color=INK, label="= $D_j$")]
    ax.legend(handles=handles, loc="upper left", ncol=4, fontsize=7.8, handlelength=1.2, columnspacing=1.0)
    ax.text(0.01, 0.885, "a constant threshold $t$ = .5 would reject the 2nd candidate and admit the 3rd",
            transform=ax.transAxes, fontsize=7.6, color=INK2, ha="left", va="top")
    soft_axes(ax, "y")
    save(fig, "fig06_objective")


# ----------------------------------------------------------------------------
# fig07: admission rule (Proposition 2a / C1)
# ----------------------------------------------------------------------------
def admission_curve(qj_values, qi=.9, outside_mass=0.):
    return np.array([admission_cutoff(qi, float(qj), outside_mass=outside_mass)["affinity_cutoff"]
                     if qj <= qi else np.nan for qj in qj_values])


def fig07_admission():
    qi, t_const = .9, .5
    qj = np.linspace(.001, .9, 3600)
    rbar = admission_curve(qj, qi)
    fig = plt.figure(figsize=(15.5, 5.3))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.28)
    ax = fig.add_subplot(grid[0])
    ax.fill_between(qj, 0, rbar, color=TEAL_L, lw=0)
    ax.fill_between(qj, rbar, t_const, where=rbar < t_const, facecolor="none", edgecolor=RED, hatch="////",
                    lw=0, alpha=0.55)
    ax.fill_between(qj, t_const, rbar, where=rbar > t_const, facecolor="none", edgecolor=AMBER, hatch="\\\\\\\\",
                    lw=0, alpha=0.75)
    ax.plot(qj, rbar, color=TEAL, lw=2.2)
    ax.axhline(t_const, color=RED, lw=1.6, ls=(0, (5, 3)))
    ax.text(.55, .2, "admit $j$", fontsize=10, color=INK, ha="center", weight="semibold")
    ax.text(.25, .92, "reject $j$", fontsize=10, color=INK, ha="center", weight="semibold")
    v85, v10 = (admission_cutoff(qi, q)["affinity_cutoff"] for q in (.85, .10))
    ax.plot([.85, .10], [v85, v10], "o", ms=8, mfc=INK, mec="white", mew=2, zorder=6)
    ax.annotate(f"$q_j$ = .85: admitted below $r$ = {fmt(v85)}", (.85, v85), xytext=(.84, .985),
                fontsize=8.4, color=INK, ha="right", va="top", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate(f"$q_j$ = .10: admitted below $r$ = {fmt(v10)}", (.10, v10), xytext=(.17, .33),
                fontsize=8.4, color=INK, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(0, .9)
    ax.set_ylim(0, 1)
    ax.set_xlabel("quality $q_j$ of the candidate")
    ax.set_ylabel("identity affinity $r_{ij}$ to the kept box")
    ax.set_title("(a)  Free slot: who may join a kept box of quality .9", loc="left")
    handles = [Line2D([], [], color=TEAL, lw=2.2, label="exact cut-off $\\bar r(q_j)$"),
               Line2D([], [], color=RED, lw=1.6, ls=(0, (5, 3)), label="constant threshold $t$ = .5"),
               Patch(facecolor="white", edgecolor=RED, hatch="////", label="constant rule admits, optimum rejects"),
               Patch(facecolor="white", edgecolor=AMBER, hatch="\\\\\\\\", label="constant rule rejects, optimum admits")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)
    ax.grid(True, axis="both")
    ax = fig.add_subplot(grid[1])
    band = np.linspace(.06, .10, 4001)
    info = [admission_cutoff(qi, float(q)) for q in band]
    values = np.array([x["affinity_cutoff"] for x in info])
    branches = np.array([x["branch"] for x in info])
    styles = {1: (GREY, "(i) no admission"), 2: (RED, "(ii) root below $\\theta$"), 3: (VIOLET, "(iii) jump at $\\theta$"),
              5: (AMBER, "(v) quadratic root, Eq. 7"), 4: (TEAL, "(iv) price = penalty")}
    for branch, (color, label) in styles.items():
        mask = branches == branch
        if mask.any():
            ax.plot(band, np.where(mask, values, np.nan), color=color, lw=2.6, label=label)
    ax.axvline(DEFAULTS["rho"] / (1 + DEFAULTS["eta"]), color=AXIS, lw=0.9)
    ax.set_xlim(.06, .10)
    ax.set_ylim(0, .42)
    ax.set_xticks([.06, .07, .08, .09, .10], [".06", ".07", ".08", ".09", ".10"])
    ax.set_xlabel("$q_j$")
    ax.set_ylabel("cut-off $\\bar r$")
    ax.set_title("(b)  Where all five branches meet", loc="left")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.text(.0995, .012, "left of $\\rho/(1+\\eta)$ ≈ .067 no candidate\npays its price", fontsize=7.2, color=INK2,
            ha="right", va="bottom", linespacing=1.2)
    ax.grid(True, axis="both")
    ax = fig.add_subplot(grid[2])
    spread_grid = np.linspace(.1, .9, 1601)
    curves = []
    for kept, color in ((.9, TEAL), (.7, AMBER), (.5, VIOLET)):
        for outside, ls in ((0., "-"), (1., (0, (4, 2))), (2., (0, (1, 1.5)))):
            domain = np.linspace(.001, kept, 1200)
            ax.plot(domain, admission_curve(domain, kept, outside), color=color, lw=1.6, ls=ls)
            curves.append(admission_curve(spread_grid, kept, outside))
    stack = np.vstack(curves)
    spread = float(np.nanmax(np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)))
    assert spread < .02, spread
    ax.set_xlim(0, .9)
    ax.set_ylim(0, 1)
    ax.set_xlabel("$q_j$")
    ax.set_ylabel("cut-off $\\bar r$")
    ax.set_title("(c)  Nine kept-box settings, one rule", loc="left")
    handles = [Line2D([], [], color=TEAL, lw=2, label="$q_i$ = .9"), Line2D([], [], color=AMBER, lw=2, label="$q_i$ = .7"),
               Line2D([], [], color=VIOLET, lw=2, label="$q_i$ = .5"),
               Line2D([], [], color=INK2, lw=1.6, label="$a$ = 1"),
               Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), label="$a$ = 2"),
               Line2D([], [], color=INK2, lw=1.6, ls=(0, (1, 1.5)), label="$a$ = 3")]
    ax.legend(handles=handles, loc="lower right", ncol=2, fontsize=7.6)
    ax.text(.03, .95, f"largest spread for $q_j$ ≥ .1: {fmt(spread, 4)}\n($a$ = 1 + outside mass of $j$)",
            fontsize=8, color=INK, va="top", linespacing=1.3)
    ax.grid(True, axis="both")
    save(fig, "fig07_admission_rule")


# ----------------------------------------------------------------------------
# fig08: exchange rule (Proposition 2b / C2)
# ----------------------------------------------------------------------------
def exchange_curve(qj_values, qi=.9, qi_prime=.85):
    return np.array([exchange_boundary(qi, qi_prime, float(qj))["affinity_boundary"] for qj in qj_values])


def verify_exchange(qi=.9, qi_prime=.85):
    """The closed form against the executed objective on a grid, away from the boundary."""
    for qj in np.linspace(.08, .84, 39):
        boundary = exchange_boundary(qi, qi_prime, float(qj))["affinity_boundary"]
        for r in np.linspace(0, 1, 41):
            if abs(r - boundary) < 2e-3 or abs(r - math.sqrt(DEFAULTS["theta"])) < 2e-3:
                continue
            gain = exchange_gain(qi, qi_prime, float(qj), float(r))
            assert (gain > 0) == (r > boundary), (qj, r, boundary, gain)


def fig08_exchange():
    verify_exchange()
    qi, qip, t_const = .9, .85, .5
    qj = np.linspace(.07, .9, 2400)
    rstar = exchange_curve(qj, qi, qip)
    fig = plt.figure(figsize=(15.5, 5.3))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.28)
    ax = fig.add_subplot(grid[0])
    ax.fill_between(qj, rstar, 1, color=AMBER_L, lw=0)
    ax.fill_between(qj, 0, rstar, color=TEAL_L, lw=0)
    ax.fill_between(qj, rstar, t_const, where=rstar < t_const, facecolor="none", edgecolor=RED, hatch="////", lw=0,
                    alpha=0.55)
    ax.fill_between(qj, t_const, rstar, where=rstar > t_const, facecolor="none", edgecolor=VIOLET, hatch="\\\\\\\\",
                    lw=0, alpha=0.6)
    ax.plot(qj, rstar, color=INK, lw=2.2)
    ax.plot(qj, np.where(qj <= qip, 1 - qj / qip, np.nan), color=GREY, lw=1.2)
    ax.axhline(t_const, color=RED, lw=1.6, ls=(0, (5, 3)))
    ax.text(.62, .9, "swap $i'$ for $j$", fontsize=10, color=INK, ha="center", weight="semibold")
    ax.text(.2, .14, "keep $i'$", fontsize=10, color=INK, ha="center", weight="semibold")
    for q_case in (.1, .5, .7):
        value = exchange_boundary(qi, qip, q_case)["affinity_boundary"]
        ax.plot([q_case], [value], "o", ms=8, mfc=INK, mec="white", mew=2, zorder=6)
        ax.annotate(fmt(value), (q_case, value), xytext=(7, 6), textcoords="offset points", fontsize=8.6,
                    color=INK, weight="semibold")
    ax.set_xlim(.07, .9)
    ax.set_ylim(0, 1)
    ax.set_xlabel("quality $q_j$ of the distinct candidate")
    ax.set_ylabel("affinity $r_{ii'}$ of the near-duplicate")
    ax.set_title("(a)  Full report, $K$ = 2: keep $i'$ or swap it for $j$", loc="left")
    handles = [Line2D([], [], color=INK, lw=2.2, label="exact boundary $r^\\star(q_j)$"),
               Line2D([], [], color=GREY, lw=1.2, label="expected-match boundary $1-q_j/q_{i'}$"),
               Line2D([], [], color=RED, lw=1.6, ls=(0, (5, 3)), label="constant threshold $t$ = .5"),
               Patch(facecolor="white", edgecolor=RED, hatch="////", label="constant rule keeps $i'$, optimum swaps"),
               Patch(facecolor="white", edgecolor=VIOLET, hatch="\\\\\\\\", label="constant rule drops $i'$, optimum keeps")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.6)
    ax.grid(True, axis="both")
    ax = fig.add_subplot(grid[1])
    for qprime, color in ((.85, INK), (.75, TEAL), (.65, AMBER)):
        domain = np.linspace(.07, .9, 1600)
        ax.plot(domain, exchange_curve(domain, qi, qprime), color=color, lw=2, label=f"$q_{{i'}}$ = {fmt(qprime)}")
        ax.plot(domain, np.where(domain <= qprime, 1 - domain / qprime, np.nan), color=color, lw=0.9, alpha=0.8,
                ls=(0, (3, 2)))
    ax.set_xlim(.07, .9)
    ax.set_ylim(0, 1)
    ax.set_xlabel("$q_j$")
    ax.set_ylabel("$r^\\star$")
    ax.set_title("(b)  The boundary falls with $q_j$", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 2))))
    labels.append("dashed: $1-q_j/q_{i'}$")
    ax.legend(handles, labels, loc="upper right", fontsize=7.8)
    ax.grid(True, axis="both")
    ax = fig.add_subplot(grid[2])
    affinity = np.linspace(0, 1, 2001)
    jump = math.sqrt(DEFAULTS["theta"])
    for q_case, color in ((.1, RED), (.5, AMBER), (.7, TEAL)):
        gains = np.array([exchange_gain(qi, qip, q_case, float(a)) for a in affinity])
        left = affinity < jump
        ax.plot(affinity[left], gains[left], color=color, lw=2)
        ax.plot(affinity[~left], gains[~left], color=color, lw=2, label=f"$q_j$ = {fmt(q_case, 1)}")
        boundary = exchange_boundary(qi, qip, q_case)["affinity_boundary"]
        ax.plot([boundary], [0], "o", ms=7, mfc=color, mec="white", mew=1.8, zorder=6)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.axvline(jump, color=AXIS, lw=1.0, ls=(0, (3, 2)))
    ax.text(jump + .015, 0.62, "$\\theta^{1/p}$ ≈ .22:\nretention starts", fontsize=7.4, color=INK2, va="bottom",
            linespacing=1.2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("$r_{ii'}$")
    ax.set_ylabel("$F(\\{i,j\\})-F(\\{i,i'\\})$")
    ax.set_title("(c)  Gain of the swap (dots: $r^\\star$)", loc="left")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.grid(True, axis="both")
    save(fig, "fig08_exchange_rule")


# ----------------------------------------------------------------------------
# fig09: the two evidence failures beyond the bound (Examples C1, C2)
# ----------------------------------------------------------------------------
def _node(ax, x, y, label, color, r=2.2, size=8.5):
    ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=2.0, zorder=4))
    text(ax, x, y, label, size=size, ha="center", z=5)


def _value_pairs(ax, conditions, labels, colors, ylabel, digits, ylim):
    for k, values in enumerate(conditions):
        ax.plot([k - 0.12, k + 0.12], values, color=AXIS, lw=2.2, zorder=1)
        for value, dx, color in zip(values, (-0.12, 0.12), colors):
            ax.plot([k + dx], [value], "o", ms=10, color=color, mec="white", mew=1.6, zorder=3)
            ax.text(k + dx + (-0.08 if dx < 0 else 0.08), value, fmt(value, digits), ha="right" if dx < 0 else "left",
                    va="center", fontsize=8.4, color=INK)
    ax.set_xticks(range(len(conditions)), labels, fontsize=8.2)
    ax.set_xlim(-0.6, len(conditions) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    soft_axes(ax, "y")


def fig09_failures():
    fig = plt.figure(figsize=(15.5, 4.8))
    grid = fig.add_gridspec(1, 4, width_ratios=[1.1, 0.95, 1.1, 0.95], wspace=0.30)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.axis("off")
    ax.set_title("(a)  Fragmentation (Example C1)", loc="left")
    pos = {"a1": (8, 30), "a2": (18, 30), "a3": (8, 15), "a4": (18, 15), "b": (40, 22)}
    ax.add_patch(FancyBboxPatch((3, 9), 20, 27, boxstyle="round,pad=0,rounding_size=3", fc=TEAL_L, ec="none",
                                zorder=0))
    text(ax, 13, 5.5, "one person, $q$ = .9 each", size=7.8, ha="center", color=INK2)
    text(ax, 40, 15.0, "person $b$\n$q$ = .85", size=7.8, ha="center", color=INK2, linespacing=1.2)
    for u, v in (("a1", "a2"), ("a3", "a4")):
        ax.plot(*zip(pos[u], pos[v]), color=TEAL, lw=2.2)
    ax.plot(*zip(pos["a1"], pos["a3"]), color=VIOLET, lw=1.8, ls=(0, (2.2, 1.5)))
    ax.plot(*zip(pos["a2"], pos["a4"]), color=VIOLET, lw=1.8, ls=(0, (2.2, 1.5)))
    text(ax, 23.5, 22.5, "rescue\nedges", size=7.6, color=INK2, linespacing=1.15)
    for name, (x, y) in pos.items():
        _node(ax, x, y, "b" if name == "b" else f"a$_{name[1]}$", TEAL if name != "b" else AMBER)
    ax = fig.add_subplot(grid[1])
    q, r = fragmentation_instance(False)
    q2, r2 = fragmentation_instance(True)
    conditions = [(objective(q, r, [0, 2]), objective(q, r, [0, 4])),
                  (objective(q2, r2, [0, 2]), objective(q2, r2, [0, 4]))]
    _value_pairs(ax, conditions, ["fragments\nnot linked", "rescue links\nthe fragments"], [RED, TEAL],
                 "$F(S)$ at $K$ = 2", 2, (0.4, 2.3))
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=RED, ms=8, label="{a$_1$, a$_3$}: two fragments"),
                       Line2D([], [], marker="o", ls="none", color=TEAL, ms=8, label="{a$_1$, b}: two people")],
              loc="lower left", fontsize=7.6)
    ax.set_title("value of the two reports", loc="left", fontsize=9)
    ax = fig.add_subplot(grid[2])
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.axis("off")
    ax.set_title("(b)  Bridging (Example C2)", loc="left")
    pos = {"i": (7, 24), "j": (25, 24), "k": (43, 24)}
    ax.plot(*zip(pos["i"], pos["j"]), color=GREY_D, lw=2.2)
    ax.plot(*zip(pos["j"], pos["k"]), color=GREY_D, lw=2.2)
    ax.plot([pos["i"][0], pos["k"][0]], [15.5, 15.5], color=RED, lw=1.2, ls=(0, (2, 2)))
    text(ax, 16, 26.6, "$r$ = .75", size=8.0, ha="center")
    text(ax, 34, 26.6, "$r$ = .75", size=8.0, ha="center")
    text(ax, 25, 12.8, "$r_{ik}$ = 0: no shared affinity", size=7.8, ha="center", color=INK2)
    text(ax, 25, 6.0, "$\\mathcal{L}_t$ enforces $r_{ik}\\geq r_{ij}+r_{jk}-1$", size=8.0, ha="center", color=INK2)
    for name, (x, y) in pos.items():
        _node(ax, x, y, name, TEAL if name != "j" else VIOLET)
    for x, label in ((7, ".80"), (25, ".78"), (43, ".80")):
        text(ax, x, 32.0, f"$q$ = {label}", size=7.8, ha="center", color=INK2)
    ax = fig.add_subplot(grid[3])
    q, r = bridging_instance(.75)
    q2, r2 = bridging_instance(.50)
    conditions = [(objective(q, r, [1]), objective(q, r, [0])), (objective(q2, r2, [1]), objective(q2, r2, [0]))]
    _value_pairs(ax, conditions, ["learned\n.75 / .75", "consistent\n.50 / .50"], [VIOLET, TEAL],
                 "$F(S)$ at $K$ = 1", 3, (.855, .895))
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=VIOLET, ms=8, label="{j}: the bridge"),
                       Line2D([], [], marker="o", ls="none", color=TEAL, ms=8, label="{i}: an object")],
              loc="upper right", fontsize=7.6)
    ax.set_title("value of the two reports", loc="left", fontsize=9)
    save(fig, "fig09_evidence_failures")


# ----------------------------------------------------------------------------
# fig10: Algorithm 1, checked allocation
# ----------------------------------------------------------------------------
def fig10_allocation_flow():
    fig, ax = canvas(16, 6.3, 160, 63)
    text(ax, 1.5, 61.0, "Algorithm 1: checked allocation (App. D; dialdet/solver.py, dialdet/certificate.py)",
         size=10.5, weight="semibold")
    for x, y, w, h, fc, ec, title, lines in (
            (1.5, 33.5, 24, 19, GREY_L, AXIS, "inputs", ["$(q, r, d)$ computed once", "budget $K$",
                                                       "$(\\rho,\\eta,\\lambda,p,\\theta)$ fixed"]),
            (29.5, 33.5, 25, 19, "white", GREY_D, "1  executed objective",
             ["round $a$, $b$, $c$ to $\\delta=2^{-30}$", "split the $\\tilde r$-graph into",
              "components; > 256: weakest edges"])):
        card(ax, x, y, w, h, fc=fc, ec=ec, lw=1.1, r=1.0)
        text(ax, x + 1.2, y + h - 2.8, title, size=8.8, weight="semibold")
        for k, line in enumerate(lines):
            text(ax, x + 1.2, y + h - 7.0 - 3.4 * k, line, size=7.8)
    arrow(ax, (25.7, 43.0), (29.3, 43.0), lw=1.3, ms=10)
    card(ax, 58.5, 44.5, 33.5, 14.0, fc=TEAL_L, ec=TEAL, lw=1.1, r=1.0)
    text(ax, 59.7, 55.8, "≤ 12 candidates: enumerate", size=8.8, weight="semibold")
    text(ax, 59.7, 51.6, "every subset → exact curve per size", size=7.8)
    text(ax, 59.7, 48.2, "$\\ell_C(k)=u_C(k)$", size=8.2)
    text(ax, 91.0, 46.0, "97.6% of components", size=7.0, color=INK2, ha="right")
    card(ax, 58.5, 23.0, 33.5, 19.0, fc=AMBER_L, ec=AMBER, lw=1.1, r=1.0)
    text(ax, 59.7, 39.3, "larger: search + bound", size=8.8, weight="semibold")
    text(ax, 59.7, 35.2, "beam width 64 + first-improvement", size=7.8)
    text(ax, 59.7, 32.0, "swaps → $\\ell_C(k)$", size=7.8)
    text(ax, 59.7, 28.2, "LP per size: coverage assignments,", size=7.8)
    text(ax, 59.7, 25.0, "McCormick rows, clique cuts → $u_C(k)$", size=7.8)
    arrow(ax, (54.7, 46.0), (58.3, 51.5), lw=1.2, ms=9)
    arrow(ax, (54.7, 40.0), (58.3, 32.5), lw=1.2, ms=9)
    card(ax, 96.0, 30.0, 27.5, 22.0, fc="white", ec=GREY_D, lw=1.1, r=1.0)
    text(ax, 97.2, 49.2, "2  max-plus over sizes", size=8.8, weight="semibold")
    text(ax, 97.2, 44.8, "$L_t(b)=\\max_k L_{t-1}(b-k)+\\ell_{C_t}(k)$", size=7.6)
    text(ax, 97.2, 40.6, "$U_t(b)=\\max_k \\mathrm{rd}_{\\uparrow}[U_{t-1}(b-k)+u_{C_t}(k)]$", size=7.6)
    text(ax, 97.2, 36.0, "lower side exact on the grid;", size=7.6, color=INK2)
    text(ax, 97.2, 33.0, "upper side rounded upward", size=7.6, color=INK2)
    arrow(ax, (92.2, 51.5), (95.8, 45.0), lw=1.2, ms=9)
    arrow(ax, (92.2, 32.5), (95.8, 37.0), lw=1.2, ms=9)
    card(ax, 127.5, 30.0, 31.0, 22.0, fc="white", ec=GREY_D, lw=1.1, r=1.0)
    text(ax, 128.7, 49.2, "3  checked gap (Thm. 1)", size=8.8, weight="semibold")
    text(ax, 128.7, 44.6, "$L_\\delta=F_\\delta(S)$ on the unsplit", size=7.8)
    text(ax, 128.7, 41.4, "objective; $B_\\delta$ adds removed coverage", size=7.8)
    text(ax, 128.7, 36.4, "$F^\\star-F(S)\\leq g_F=B_\\delta-L_\\delta+2\\varepsilon_g$", size=8.0)
    text(ax, 128.7, 32.6, "$\\varepsilon_g=2.6\\cdot10^{-6}$ at $K$ = 100, $N$ = 500", size=7.4, color=INK2)
    arrow(ax, (123.7, 41.0), (127.3, 41.0), lw=1.3, ms=10)
    statuses = [("rounded optimum", "$B_\\delta=L_\\delta$", "78.0%", TEAL),
                ("certified", "$g_F\\leq$ 1.5% of $\\max(B_\\delta+\\varepsilon_g,1)$", "20.8%", TEAL_M),
                ("uncertified", "larger gap; $S$ is still returned", "1.16%", AMBER),
                ("fallback", "numerical-integrity failure → tuned $L$", ".04%", RED)]
    text(ax, 1.5, 25.0, "4  status of every image", size=8.8, weight="semibold")
    text(ax, 1.5, 21.4, "audit shares reported in the paper (Table F2)", size=7.4, color=INK2)
    for k, (name, rule, share, color) in enumerate(statuses):
        x = 1.5 + k * 39.0
        card(ax, x, 3.0, 37.0, 14.5, fc="white", ec=color, lw=1.6, r=1.0)
        text(ax, x + 1.4, 14.2, name, size=8.8, weight="semibold")
        text(ax, x + 1.4, 10.2, rule, size=7.8)
        text(ax, x + 35.6, 5.6, share, size=12, ha="right", weight="semibold")
    arrow(ax, (143.0, 29.8), (143.0, 17.8), lw=1.2, ms=9)
    text(ax, 141.5, 23.6, "every image exports a record;\nan independent checker replays\nit in exact rationals",
         size=7.3, color=INK2, ha="right", linespacing=1.2)
    save(fig, "fig10_checked_allocation")


# ----------------------------------------------------------------------------
# fig11: cardinality curves and the max-plus combination, computed
# ----------------------------------------------------------------------------
def fig11_cardinality():
    q, r, identity, group, budget = synthetic_allocation_instance()
    result = allocate(q, r, budget)
    cert = result["certificate"]
    assert cert["status"] in ("certified", "rounded_optimum") and result["certificate_check"]["valid"]
    to_value = lambda v: None if v is None else v / GRID_SCALE  # noqa: E731
    fig = plt.figure(figsize=(15.5, 4.8))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.0], wspace=0.28)
    ax = fig.add_subplot(grid[0])
    ax.axis("off")
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.set_title(f"(a)  Synthetic instance, $K$ = {budget}", loc="left")
    comps = cert["components"]
    palette = [AMBER, VIOLET, TEAL]
    positions, spans = {}, []
    x_offset = 0.0
    for comp in comps:
        members = comp["members"]
        idents = sorted(set(identity[members].tolist()))
        start = x_offset
        for col, ident in enumerate(idents):
            items = [m for m in members if identity[m] == ident]
            for row, m in enumerate(items):
                positions[m] = (x_offset + col * 3.0 + (row % 2) * 0.9, 1.5 + row * 2.6)
        x_offset += len(idents) * 3.0 + 4.2
        spans.append((start, x_offset - 4.2))
    retained = build_objective(q, r, DEFAULTS).retained
    for i in range(len(q)):
        for j in range(i + 1, len(q)):
            if retained[i, j] > 0:
                same = identity[i] == identity[j]
                ax.plot(*zip(positions[i], positions[j]), color=GREY_D if same else AXIS, lw=1.2 if same else 0.8,
                        zorder=1)
    selected = set(result["selected"])
    comp_of = {m: index for index, comp in enumerate(comps) for m in comp["members"]}
    for m, (x, y) in positions.items():
        color = palette[comp_of[m] % 3]
        ax.add_patch(Circle((x, y), 0.62 + 0.55 * q[m], fc=color if m in selected else "white", ec=color, lw=1.6,
                            zorder=3))
    for (start, end), comp in zip(spans, comps):
        method = "beam + LP" if comp["method"] == "beam_lp" else "enumerated"
        ax.text((start + end) / 2 + 0.4, -1.6, f"{len(comp['members'])} candidates\n{method}", fontsize=7.6,
                ha="center", va="top", color=INK, linespacing=1.2)
    ax.set_xlim(-1.5, x_offset - 3.0)
    ax.set_ylim(-5.5, 9.5)
    ax.text(0.0, -0.02, "node size: $q$;  filled: reported;  dark edges: same identity;\n"
            "light edges: retained cross-identity affinities", transform=ax.transAxes, fontsize=7.4, color=INK2,
            va="top", linespacing=1.3)
    ax = fig.add_subplot(grid[1])
    for index, comp in enumerate(comps):
        color = palette[index % 3]
        lower = [to_value(x["value_grid"]) for x in comp["lower"]]
        upper = [to_value(x["value_grid"]) for x in comp["upper"]]
        ks = np.arange(len(lower))
        ax.plot(ks, lower, color=color, marker="o", ms=4.5, lw=1.8, label=f"{len(comp['members'])} cand.: $\\ell_C(k)$")
        if comp["method"] == "beam_lp":
            ax.fill_between(ks, lower, upper, color=color, alpha=0.18, lw=0)
            ax.plot(ks, upper, color=color, lw=1.2, ls=(0, (3, 2)), label="LP bound $u_C(k)$")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("boxes taken from the component, $k$")
    ax.set_ylabel("objective value")
    ax.set_title("(b)  One curve per component and size", loc="left")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.grid(True, axis="both")
    ax = fig.add_subplot(grid[2])
    lower_total = np.array([to_value(v) for v in cert["lower_dp"]["tables"][-1]])
    upper_total = np.array([to_value(v) for v in cert["upper_dp"]["tables"][-1]])
    sizes = np.arange(len(lower_total))
    gaps = upper_total - lower_total
    gate = .015 * np.maximum(upper_total, 1.0)
    ax.bar(sizes, gaps, width=0.5, color=TEAL, label="max-plus gap $U(b)-L(b)$")
    ax.plot(sizes, gate, color=RED, lw=1.6, ls=(0, (5, 3)), label="gate: 1.5% of max$(U,1)$")
    best = int(cert["lower_dp"]["budget_used"])
    ax.text(0.04, 0.95, f"returned report: {len(result['selected'])} boxes (size {best})\n$g_F$ = {result['gap']:.4f} "
            f"({100 * result['gap'] / max(result['upper_bound'], 1.0):.2f}% of the bound)\n"
            f"status: {cert['status'].replace('_', ' ')}", transform=ax.transAxes, fontsize=7.8, color=INK, va="top",
            linespacing=1.35)
    ax.text(best, gaps[best] + 0.002, "returned", ha="center", va="bottom", fontsize=7.4, color=INK)
    ax.set_xlabel("report size $b\\leq K$")
    ax.set_ylabel("objective units")
    ax.set_title("(c)  Checked gap by report size", loc="left")
    ax.legend(loc="center left", fontsize=7.6)
    ax.set_ylim(0, max(gate.max(), gaps.max()) * 1.6)
    soft_axes(ax, "y")
    save(fig, "fig11_cardinality_curves")


# ----------------------------------------------------------------------------
# fig12: finite-family risk control (Theorem C2, Eq. 9)
# ----------------------------------------------------------------------------
def fig12_risk():
    fig = plt.figure(figsize=(15.5, 4.7))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.15, 0.95], wspace=0.30)
    ax = fig.add_subplot(grid[0])
    rhos = [.02, .04, .06, .08, .12, .16]
    lams = [1, 1.25, 1.5, 2]
    for a, rho in enumerate(rhos):
        for b_, lam in enumerate(lams):
            deployed = (rho, lam) == SELECTED_POLICY
            ax.add_patch(Rectangle((b_ + 0.06, a + 0.06), 0.88, 0.88, fc=TEAL if deployed else GREY_L,
                                   ec=TEAL if deployed else AXIS, lw=1.0))

    ax.set_xlim(0, 9.2)
    ax.set_ylim(0, 6)
    ax.set_xticks(np.arange(4) + 0.5, [f"{v:g}" for v in lams])
    ax.set_yticks(np.arange(6) + 0.5, [fmt(v) for v in rhos])
    ax.set_xlabel("redundancy weight $\\lambda$", loc="left")
    ax.set_ylabel("price per box $\\rho$")
    ax.set_title("(a)  24 configurations, 48 hypotheses", loc="left")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    steps = [f"1  run the complete policy, fallback\n    included, on {PAPER_F1[0][1]:,} calibration images",
             "2  bound mean waste and shortfall by\n    Eq. 9 with $J$ = 48, $\\alpha$ = .05",
             f"3  {FEASIBLE} configurations meet (.05, .10);\n    keep the development-AP maximizer"]
    for step, top in zip(steps, (5.75, 4.05, 2.35)):
        ax.text(4.5, top, step, fontsize=7.9, color=INK, va="top", linespacing=1.35)
    ax.add_patch(Rectangle((4.55, 0.32), 0.32, 0.32, fc=TEAL, ec="none"))
    ax.text(5.0, 0.48, f"deployed $(\\rho,\\lambda)$ = ({fmt(SELECTED_POLICY[0])}, {SELECTED_POLICY[1]:g})", fontsize=7.9,
            color=INK, va="center")
    ax = fig.add_subplot(grid[1])
    h = math.log(2 * 48 / .05)
    labels = [row[0] for row in PAPER_F1]
    ypos = np.arange(len(labels))[::-1]
    for y, (label, n, mean, var, bound, target, audit) in zip(ypos, PAPER_F1):
        parts = [(mean, GREY, "calibration mean $\\bar R$"), (math.sqrt(2 * var * h / n), AMBER, "$\\sqrt{2s^2h/n}$"),
                 (7 * h / (3 * (n - 1)), VIOLET, "$7h/[3(n-1)]$")]
        left = 0.0
        for value, color, name in parts:
            ax.barh(y, value - 0.0008, left=left + 0.0004, height=0.4, color=color, label=name if y == ypos[0] else None)
            left += value
        ax.text(left + .003, y, f"U = {fmt(left, 3)}", va="center", fontsize=8.3, color=INK, weight="semibold")
        if target is not None:
            ax.plot([target, target], [y - 0.3, y + 0.3], color=RED, lw=2.0)
        ax.plot([audit], [y + 0.34], marker="v", ms=7, color=INK, mec="white", mew=1)
    ax.plot([], [], color=RED, lw=2, label="predeclared target")
    ax.plot([], [], marker="v", ls="none", color=INK, label="audit mean")
    ax.set_yticks(ypos, labels)
    ax.set_xlim(0, .2)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("per-image risk")
    ax.set_title("(b)  Anatomy of the reported bounds (Table F1)", loc="left")
    ax.legend(loc="upper right", fontsize=7.4)
    soft_axes(ax, "x")
    ax.text(0.0, -0.22, "$h=\\log(2J/\\alpha)=\\log 1920\\approx7.56$. HP: top quintile of images by $H$, monitored.",
            transform=ax.transAxes, fontsize=7.4, color=INK2, va="top")
    ax = fig.add_subplot(grid[2])
    n = np.linspace(200, 6000, 400)
    for var, color, name in ((PAPER_F1[0][3], AMBER, f"$s^2$ = {fmt(PAPER_F1[0][3], 4)} (waste)"),
                             (PAPER_F1[2][3], VIOLET, f"$s^2$ = {fmt(PAPER_F1[2][3], 4)} (HP shortfall)")):
        ax.plot(n, np.sqrt(2 * var * h / n) + 7 * h / (3 * (n - 1)), color=color, lw=2, label=name)
    ax.plot(n, 7 * h / (3 * (n - 1)), color=GREY, lw=1.2, ls=(0, (3, 2)), label="range term alone")
    for marker_n, label in ((PAPER_F1[2][1], f"HP, $n$ = {PAPER_F1[2][1]:,}"), (PAPER_F1[0][1], f"all, $n$ = {PAPER_F1[0][1]:,}")):
        ax.axvline(marker_n, color=AXIS, lw=1.0)
        ax.text(marker_n + 80, .118, label, fontsize=7.6, color=INK2, rotation=90, va="top")
    ax.set_xlim(200, 6000)
    ax.set_ylim(0, .12)
    ax.set_xlabel("calibration images $n$")
    ax.set_ylabel("bound overhead $U-\\bar R$")
    ax.set_title(claim("(c)  Why HP is monitored", "(c)  Bound overhead against $n$"), loc="left")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(True, axis="both")
    save(fig, "fig12_risk_control")


# ----------------------------------------------------------------------------
# fig13: data roles (Table B1)
# ----------------------------------------------------------------------------
def fig13_data_roles():
    fig, ax = canvas(16, 5.4, 160, 54)
    text(ax, 1.5, 52.4, "Data roles on CrowdHuman (Table B1): every reported number comes from images that no "
         "fitted component has seen", size=10.5, weight="semibold")

    def node(x, y, w, h, title, sub, fc, ec):
        card(ax, x, y, w, h, fc=fc, ec=ec, lw=1.1, r=1.0)
        text(ax, x + 1.2, y + h - 2.6, title, size=8.8, weight="semibold")
        text(ax, x + 1.2, y + h - 5.6, sub, size=7.6, color=INK2, va="top", linespacing=1.3)

    node(1.5, 24.0, 23.0, 18.0, "train, 15,000", "CrowdHuman\ntraining split", GREY_L, AXIS)
    node(31.0, 35.5, 33.0, 11.0, "deployed R50-FPN", "trained on all 15,000 images", "white", GREY_D)
    node(31.0, 15.0, 33.0, 16.5, "4 fold detectors", "11,250 images each; candidates\non the other 3,750, so no image\n"
         "meets its own detector", "white", GREY_D)
    node(70.0, 24.0, 26.0, 9.5, "encoder training", "13,000 images", TEAL_L, TEAL)
    node(70.0, 11.5, 26.0, 10.5, "development", "2,000 images: all tuning,\ntemperature, $(\\rho,\\lambda)$", AMBER_L, AMBER)
    node(104.0, 35.5, 25.0, 11.0, "calibration", "2,000 val images:\nrisk bounds only", VIOLET_L, VIOLET)
    node(133.0, 35.5, 25.5, 11.0, "audit", "2,370 val images: every\nreported CrowdHuman number", TEAL_L, TEAL)
    node(104.0, 18.0, 54.5, 10.5, "val, 4,370", "CrowdHuman validation split, divided once with a recorded seed",
         GREY_L, AXIS)
    arrow(ax, (24.7, 37.0), (30.8, 40.5), lw=1.2, ms=9)
    arrow(ax, (24.7, 29.0), (30.8, 24.0), lw=1.2, ms=9)
    arrow(ax, (64.2, 27.0), (69.8, 28.5), lw=1.2, ms=9)
    arrow(ax, (64.2, 20.5), (69.8, 17.0), lw=1.2, ms=9)
    arrow(ax, (64.2, 41.0), (103.8, 41.0), lw=1.2, ms=9)
    text(ax, 84.0, 43.0, "processes calibration and audit images", size=7.4, color=INK2, ha="center")
    arrow(ax, (116.5, 28.7), (116.5, 35.3), lw=1.2, ms=9)
    arrow(ax, (145.8, 28.7), (145.8, 35.3), lw=1.2, ms=9)
    card(ax, 1.5, 1.0, 157.0, 7.8, fc=GREY_L, ec="none", r=1.0)
    text(ax, 3.0, 6.2, "8k replicate: detector and encoder trained on 8,000 images (controlled setting).", size=7.9)
    text(ax, 3.0, 3.2, "Public checkpoints (COCO detectors, CrowdDet, DDQ, CrowdHuman DINO-R50, CityPersons R50-FPN): "
         "encoders cross-fitted on halves of the evaluation split, metrics on the union, no risk certificate.",
         size=7.9)
    save(fig, "fig13_data_roles")


# ----------------------------------------------------------------------------
# Results reported in the paper
# ----------------------------------------------------------------------------
def fig14_settings():
    fig = plt.figure(figsize=(15.5, 7.6))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.22)
    ax = fig.add_subplot(grid[0])
    rows = PAPER_TABLE1
    y, labels, headers = [], [], []
    position = 0.0
    for k, row in enumerate(rows):
        if k == 0 or rows[k - 1][0] != row[0]:
            position -= 1.6
            headers.append((row[0], position + 0.55))
        position -= 1
        y.append(position)
        labels.append(row[1] + (" ◦" if row[2] else ""))
    y = np.array(y)
    d100 = np.array([r[7] for r in rows])
    hw = np.array([r[8] for r in rows])
    d10 = np.array([r[10] for r in rows])
    ax.hlines(y, d100 - hw, d100 + hw, color=TEAL, lw=2.0, alpha=0.9)
    for yy, d, sig in zip(y, d100, [r[9] for r in rows]):
        ax.plot([d], [yy], "o", ms=7.5, mfc=TEAL if sig else "white", mec=TEAL, mew=1.8, zorder=4)
    ax.plot(d10, y, "D", ms=6.5, mfc=AMBER, mec="white", mew=1.2, zorder=4)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(y, labels)
    names = {"COCO": "COCO, AP", "CrowdHuman": "CrowdHuman, AP$_{50}$",
             "CityPersons": "CityPersons, MR$^{-2}$ (sign-flipped)"}
    for name, pos in headers:
        ax.text(-0.52, pos, names[name], fontsize=8.8, weight="semibold", color=INK, va="center")
    ax.set_xlim(-0.55, 2.25)
    ax.set_ylim(min(y) - 0.8, 0.2)
    ax.set_xlabel("gain of DIAL-Det S over the tuned local rule L")
    ax.set_title(claim("(a)  Sixteen settings on frozen candidates (Table 1)",
                       f"(a)  {len(PAPER_TABLE1)} settings on frozen candidates (Table 1)"), loc="left")
    handles = [Line2D([], [], color=TEAL, marker="o", ms=7, mfc=TEAL, lw=2, label="$K$ = 100 with 95% paired interval; survives Holm"),
               Line2D([], [], color=TEAL, marker="o", ms=7, mfc="white", lw=2, label="$K$ = 100, not significant after Holm"),
               Line2D([], [], color=AMBER, marker="D", ms=6, ls="none",
                      label=claim("$K$ = 10, all sixteen survive Holm",
                                  f"$K$ = 10, {sum(r[11] for r in PAPER_TABLE1)} of {len(PAPER_TABLE1)} survive Holm"))]
    ax.legend(handles=handles, loc="upper right", fontsize=7.8)
    soft_axes(ax, "x")
    ax.text(0.0, -0.075, claim("◦ one-to-one detector. Every point estimate is positive, and each $K$ = 10 gain exceeds the "
                               "$K$ = 100 gain of its setting.", measured_settings_note()),
            transform=ax.transAxes, fontsize=7.6, color=INK2, va="top")
    ax = fig.add_subplot(grid[1])
    markers = {"COCO": ("o", TEAL), "CrowdHuman": ("s", AMBER), "CityPersons": ("^", VIOLET)}
    for dataset, (marker, color) in markers.items():
        for r in [r for r in rows if r[0] == dataset]:
            ax.plot(r[3], r[7], marker, ms=8.5, mfc=color if not r[2] else "white", mec=color, mew=1.8, zorder=4)
        ax.plot([], [], marker, ms=8, mfc=color, mec=color, ls="none", label=dataset)
    notes = {"Faster R-CNN, HP": ("COCO high-pressure subset", (-8, 2), "right"),
             "R50-FPN (focal)": ("CrowdHuman focal", (-9, -3), "right"),
             "YOLO26s O2O": ("YOLO26s O2O", (8, -4), "left"),
             "DDQ-DETR": ("DDQ-DETR", (-8, -10), "right")}
    for r in rows:
        if r[1] in notes:
            label, offset, ha = notes[r[1]]
            ax.annotate(label, (r[3], r[7]), xytext=offset, textcoords="offset points", fontsize=7.6, color=INK, ha=ha)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("native allocation shortfall $r_N=(Q-C)/Q$ (%)")
    ax.set_ylabel("$\\Delta_{100}$ in the dataset metric")
    ax.set_title(claim("(b)  More left to allocate, larger gain", "(b)  Gain against the native shortfall"), loc="left")
    ax.legend(loc="upper left", fontsize=8)
    ax.text(0.98, 0.04, claim("open marker: one-to-one detector\n\nPaper, Fig. 3d: recovered matches grow\nlinearly with $r_N$: slope .15 "
            "[.13, .16], $r$ = .97;\nfrom the other fifteen settings the focal\nrate is predicted at .85, observed .87",
            measured_regression_note()),
            transform=ax.transAxes, fontsize=7.4, color=INK2, ha="right", va="bottom", linespacing=1.3)
    ax.grid(True, axis="both")
    save(fig, "fig14_results_settings")


def fig15_decoders():
    rows = PAPER_TABLE2
    order = sorted(range(len(rows)), key=lambda k: rows[k][2])
    names = [rows[k][1] for k in order]
    colors = {"native": GREY, "own": VIOLET, "ours": AMBER}
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.8), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.9, 1.0], wspace=0.10))
    ypos = np.arange(len(order))
    metrics = [(2, "CrowdHuman AP$_{50}$ ↑", (87.0, 89.6), 2), (4, "CrowdHuman MR$^{-2}$ ↓", (39.9, 42.6), 2),
               (6, "decode time, ms ↓", (0, 4.2), 2), (8, "COCO AP, Faster R-CNN ↑", (40.0, 41.5), 2)]
    for ax, (index, title, lim, digits) in zip(axes, metrics):
        for yv, k in zip(ypos, order):
            value = rows[k][index]
            if value is None:
                ax.text(lim[0] + 0.02 * (lim[1] - lim[0]), yv, "not run on COCO", fontsize=7.2, color=INK2, va="center")
                continue
            ours = rows[k][1] == "DIAL-Det S"
            color = TEAL if ours else colors[rows[k][0]]
            if index == 6:
                ax.barh(yv, value, height=0.5, color=color)
            else:
                ax.hlines(yv, lim[0], value, color=GRID, lw=1.0, zorder=1)
                ax.plot([value], [yv], "o", ms=8 if ours else 6.5, mfc=color, mec="white", mew=1.4, zorder=3)
        ax.set_xlim(*lim)
        ax.set_title(title, loc="left", fontsize=9.5)
        soft_axes(ax, "x")
        best = [rows[k][index] for k in order if rows[k][1] == "DIAL-Det S"][0]
        if best is not None:
            ax.text(best, len(order) - 0.35, f"{best:.{digits}f}", fontsize=8.2, color=INK, ha="center", weight="semibold")
    axes[0].set_yticks(ypos, names)
    for tick in axes[0].get_yticklabels():
        if tick.get_text() == "DIAL-Det S":
            tick.set_fontweight("bold")
            tick.set_color(INK)
    handles = [Patch(color=GREY, label="native scores"), Patch(color=VIOLET, label="method's own evidence"),
               Patch(color=AMBER, label="our $(q,r)$; * adaptation"), Patch(color=TEAL, label="DIAL-Det S")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.2, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(claim("Eleven decoders", f"{len(PAPER_TABLE2) - 1} decoders") + " re-run on the same frozen candidates, $K$ = 100 (Table 2): CrowdHuman focal "
                 "R50-FPN with frozen native scores, and COCO Faster R-CNN", x=0.01, ha="left", fontsize=10.5,
                 fontweight="semibold", y=1.02)
    save(fig, "fig15_results_decoders")


def fig16_budgets():
    k = PAPER_F5["K"]
    x = np.arange(len(k))
    fig = plt.figure(figsize=(15.5, 4.4))
    grid = fig.add_gridspec(1, 3, wspace=0.28)
    ax = fig.add_subplot(grid[0])
    adm, rep = np.array(PAPER_F5["admissions"]), np.array(PAPER_F5["replacements"])
    ax.bar(x, adm - 0.006, width=0.5, color=TEAL, label="admissions into free slots")
    ax.bar(x, rep - 0.006, bottom=adm + 0.006, width=0.5, color=AMBER, label="replacements of duplicates")
    for xx, a, r_, share in zip(x, adm, rep, PAPER_F5["replacement_share"]):
        ax.text(xx, a + r_ + 0.03, f"{share}% repl.", ha="center", fontsize=7.8, color=INK)
    ax.set_xticks(x, [str(v) for v in k])
    ax.set_xlabel("budget $K$")
    ax.set_ylabel("recovered matches, % of $\\sum Q$")
    ax.set_ylim(0, 1.75)
    ax.set_title("(a)  Where recovered matches come from", loc="left")
    ax.legend(loc="upper right", fontsize=7.8)
    soft_axes(ax, "y")
    ax = fig.add_subplot(grid[1])
    ax.plot(x, PAPER_F5["gain_coco_hp_ap"], color=AMBER, marker="D", ms=6, label="COCO-HP, AP")
    ax.plot(x, PAPER_F5["gain_crowdhuman_ap50"], color=TEAL, marker="o", ms=6, label="CrowdHuman focal, AP$_{50}$")
    for series, dy in ((PAPER_F5["gain_coco_hp_ap"], 7), (PAPER_F5["gain_crowdhuman_ap50"], -14)):
        for idx in (0, len(x) - 1):
            ax.annotate(fmt(series[idx]), (x[idx], series[idx]), xytext=(0, dy), textcoords="offset points",
                        ha="center", fontsize=7.8, color=INK)
    ax.set_xticks(x, [str(v) for v in k])
    ax.set_xlabel("budget $K$")
    ax.set_ylabel("gain of S over L")
    ax.set_ylim(0, 2.4)
    ax.set_title(claim("(b)  The gain rises as slots tighten", "(b)  Gain of S over L by budget"), loc="left")
    ax.legend(loc="upper right", fontsize=7.8)
    soft_axes(ax, "y")
    ax = fig.add_subplot(grid[2])
    for key, label, color, marker in (("binding", "capacity binds, Pr($H>K$)", VIOLET, "s"),
                                      ("full", "report full, Pr($|S|=K$)", TEAL, "o"),
                                      ("refill", "freed slots refilled", AMBER, "D")):
        ax.plot(x, PAPER_F5[key], color=color, marker=marker, ms=6, label=label)
    ax.set_xticks(x, [str(v) for v in k])
    ax.set_xlabel("budget $K$")
    ax.set_ylabel("share, %")
    ax.set_ylim(0, 95)
    ax.set_title(claim("(c)  The regime switches with $K$", "(c)  Shares by budget"), loc="left")
    ax.legend(loc="upper right", fontsize=7.8)
    soft_axes(ax, "y")
    save(fig, "fig16_results_budgets")


def fig17_mechanisms():
    fig = plt.figure(figsize=(15.5, 4.7))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.1], wspace=0.42)
    ax = fig.add_subplot(grid[0])
    labels = [r[0] for r in PAPER_FACTORIAL]
    values = np.array([r[1] for r in PAPER_FACTORIAL])
    hws = np.array([r[2] for r in PAPER_FACTORIAL])
    ypos = np.arange(len(labels))[::-1]
    ax.hlines(ypos, values - hws, values + hws, color=TEAL, lw=2)
    ax.plot(values, ypos, "o", ms=7.5, color=TEAL, mec="white", mew=1.4)
    for yv, v, hw in zip(ypos, values, hws):
        ax.text(v, yv + 0.24, f"{fmt(v, sign=True)} ± {fmt(hw)}", ha="center", fontsize=7.8, color=INK)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(ypos, labels, fontsize=8)
    ax.set_ylim(-0.6, len(labels) - 0.25)
    ax.set_xlim(-0.3, 0.75)
    ax.set_xlabel("$\\Delta$AP$_{50}$, 95% paired interval")
    ax.set_title("(a)  Factorial contrasts", loc="left")
    soft_axes(ax, "x")
    ax = fig.add_subplot(grid[1])
    names = ["learned\nevidence", "oracle\nquality", "identity\noracle,\nsupport", "identity\noracle", "both\noracles",
             "both +\nexact\nsearch"]
    vals = [r[1] for r in PAPER_ORACLE]
    colors = [TEAL, AMBER, AMBER, AMBER, VIOLET, GREY]
    ax.bar(np.arange(len(vals)), vals, width=0.55, color=colors)
    for xx, v in enumerate(vals):
        ax.text(xx, v + 0.03, f"{v:.2f}k", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(vals)), names, fontsize=7.6)
    ax.set_ylabel("allocation shortfall $Q-C$, thousands")
    ax.set_ylim(0, 2.0)
    ax.set_title(claim("(b)  Oracle evidence: the residual is evidence", "(b)  Oracle sequence"), loc="left")
    soft_axes(ax, "y")
    ax = fig.add_subplot(grid[2])
    pairs = [("fragmentation", "no_rescue", "fragmentation", "rescue branch", "%"),
             ("bridging", "no_transitivity", "bridging", "transitivity loss", "%"),
             ("false merges", "no_transitivity", "merges", "transitivity loss", "%"),
             ("log-mass error, p90", "no_mass_loss", "logmass_p90", "mass loss", ""),
             ("exchanges not robust\nto mass error", "no_mass_loss", "mass_robust", "mass loss", "%")]
    ypos = np.arange(len(pairs))[::-1]
    for y_, (label, removal, key, removed_label, unit) in zip(ypos, pairs):
        full, removed = PAPER_F4["full"][key], PAPER_F4[removal][key]
        if key == "mass_robust":
            full, removed = round(100 - full, 1), round(100 - removed, 1)
        ratio = removed / full if full else (1. if removed == full else 7.)
        ax.barh(y_, ratio, height=0.42, color=RED)
        digits = 2 if key == "logmass_p90" else 1
        ax.text(ratio + 0.06, y_, f"{fmt(removed, digits)}{unit} without the {removed_label}, {fmt(full, digits)}{unit} with it",
                va="center", fontsize=7.6, color=INK)
    ax.axvline(1, color=INK2, lw=0.9)
    ax.set_yticks(ypos, [p[0] for p in pairs], fontsize=8)
    ax.set_xlim(0, 7.2)
    ax.set_xlabel("failure rate without the component ÷ full model")
    ax.set_title(claim("(c)  Each component fixes its own failure", "(c)  Failure rates without each component"), loc="left")
    soft_axes(ax, "x")
    save(fig, "fig17_results_mechanisms")


def fig18_cost():
    fig = plt.figure(figsize=(15.5, 2.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1.55, 1.0], hspace=1.6, wspace=0.10)

    def segmented(ax, parts, colors, title, keys):
        total = sum(p[1] for p in parts)
        left = 0.0
        for (name, value, *_), color in zip(parts, colors):
            ax.barh(0, value - total * 0.003, left=left + total * 0.0015, height=0.55, color=color)
            left += value
        ax.set_xlim(0, total)
        ax.set_ylim(-0.5, 0.5)
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=9.8)
        handles = [Patch(color=color, label=key) for color, key in zip(colors, keys)]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.15), ncol=len(keys), fontsize=7.8,
                  handlelength=1.0, columnspacing=1.4)

    ax = fig.add_subplot(grid[0, 0])
    segmented(ax, PAPER_F2_STATUS, [TEAL, TEAL_M, AMBER, RED], "Status of every audit image (Table F2)",
              [f"{name} {label}" for name, _, label in PAPER_F2_STATUS])
    ax = fig.add_subplot(grid[1, 0])
    segmented(ax, PAPER_F3_STAGES, [GREY_D, VIOLET, AXIS, TEAL, AMBER],
              f"Decode time per image: {PAPER_F3_TOTAL['mean']:.2f} ms mean, p99 {PAPER_F3_TOTAL['p99']:.2f} ms (Table F3)",
              [f"{name} {fmt(value)} ms" for name, value in PAPER_F3_STAGES])
    ax = fig.add_subplot(grid[:, 1])
    ax.axis("off")
    tiles = [((f"{PAPER_F2_OTHER['exact_optimum_offline']}%" if PAPER_F2_OTHER["exact_optimum_offline"] != "N/A" else "N/A"), "audit images where the exact\noptimum was found off line"),
             (f"{PAPER_F2_OTHER['miss_bound_nonvacuous']}%", "images where the matching-\naudit miss bound is non-vacuous"),
             (f"{PAPER_F3_TOTAL['enumerated_candidates']}%", "candidates in components small\nenough to enumerate"),
             (f"{PAPER_F3_TOTAL['above_8ms']}%", "images above the 8 ms\nsoft target")]
    for k, (value, label) in enumerate(tiles):
        x = (k % 2) * 0.5 + 0.04
        y = 0.98 - (k // 2) * 0.55
        ax.text(x, y, value, fontsize=15, weight="semibold", color=INK, transform=ax.transAxes, va="top")
        ax.text(x, y - 0.2, label, fontsize=7.6, color=INK2, va="top", transform=ax.transAxes, linespacing=1.3)
    save(fig, "fig18_results_cost")


# ----------------------------------------------------------------------------
# fig19: the compare4 qualitative job
# ----------------------------------------------------------------------------
def fig19_qualitative_pipeline():
    fig, ax = canvas(16, 4.3, 160, 43)
    text(ax, 1.5, 41.4, "Qualitative export: one Arrhenius job, five chained stages (qualitative/dialdet_compare4_arrhenius.sh "
         "→ qualitative/dialdet_compare4.py)", size=10.5, weight="semibold")
    stages = [("1  select", "COCO val2017 images with\n≥ 8 non-crowd persons;\nseed 2024, keep 100", GREY_L, AXIS),
              ("2  export", "frozen Faster R-CNN\ncandidates, ≤ 500 per image,\nrole audit", GREY_L, AXIS),
              ("3  infer", "evidence checkpoint → $(q, r, d)$;\nfour decoders at every $K$,\ncertificates per image",
               TEAL_L, TEAL),
              ("4  render", "1×4 panels, boxes only;\nmetric card per image:\nTP, DUP, FP, FN, IoU, $Q-C$", AMBER_L, AMBER),
              ("5  pack", "<tag>_minimal.zip and\n<tag>_full.zip in the\noutputs folder", VIOLET_L, VIOLET)]
    w, gap, y0, h = 27.4, 4.6, 11.0, 26.0
    for k, (title, body, fc, ec) in enumerate(stages):
        x = 1.5 + k * (w + gap)
        card(ax, x, y0, w, h, fc=fc, ec=ec, lw=1.2, r=1.2)
        text(ax, x + 1.4, y0 + h - 3.0, title, size=9.6, weight="semibold")
        text(ax, x + 1.4, y0 + h - 6.2, body, size=7.9, color=INK, va="top", linespacing=1.4)
        if k < len(stages) - 1:
            arrow(ax, (x + w + 0.4, y0 + h / 2), (x + w + gap - 0.4, y0 + h / 2), lw=1.5, ms=12)
    gx = 1.5
    for k in range(4):
        ax.add_patch(Rectangle((gx + 1.6 + k * 1.3, y0 + 1.8 + k * 0.9), 9.0, 6.0, fc="white", ec=AXIS, lw=0.8,
                               zorder=3 + k))
    text(ax, gx + 16.0, y0 + 4.6, "100 images", size=7.6, color=INK2)
    gx = 1.5 + (w + gap)
    ax.add_patch(Rectangle((gx + 1.6, y0 + 1.6), 12.0, 7.6, fc="white", ec=AXIS, lw=0.8, zorder=3))
    for dx, dy, bw, bh in ((3.0, 2.4, 3.0, 5.6), (3.5, 2.2, 3.2, 5.9), (8.0, 2.5, 3.0, 5.4)):
        ax.add_patch(Rectangle((gx + dx, y0 + dy), bw, bh, fill=False, ec=GREY_D, lw=0.9, zorder=4))
    text(ax, gx + 15.0, y0 + 4.8, "IDs, boxes,\nscores, features", size=7.4, color=INK2, linespacing=1.2)
    gx = 1.5 + 2 * (w + gap)
    for k, label in enumerate(("NMS", "L", "G", "S")):
        card(ax, gx + 1.6 + k * 6.2, y0 + 2.0, 5.4, 4.6, fc="white" if k < 3 else TEAL, ec=TEAL, lw=1.0, r=0.6, z=3)
        text(ax, gx + 4.3 + k * 6.2, y0 + 4.3, label, size=7.8, ha="center", color="white" if k == 3 else INK,
             weight="semibold", z=4)
    gx = 1.5 + 3 * (w + gap)
    for p in range(4):
        px = gx + 1.6 + p * 6.1
        ax.add_patch(Rectangle((px, y0 + 1.6), 5.5, 4.6, fc="white", ec=AXIS, lw=0.8, zorder=3))
        ax.add_patch(Rectangle((px + 1.0, y0 + 2.2), 1.6, 3.2, fill=False, ec="#00c000", lw=1.0, zorder=4))
        ax.add_patch(Rectangle((px + 3.0, y0 + 2.4), 1.6, 3.0, fill=False, ec="#e00000" if p == 0 else "#00c000",
                               lw=1.0, zorder=4))
    gx = 1.5 + 4 * (w + gap)
    for k, label in enumerate(("minimal", "full")):
        x = gx + 2.0 + k * 12.0
        ax.add_patch(Rectangle((x, y0 + 1.6), 9.0, 6.4, fc="white", ec=VIOLET, lw=1.0, zorder=3))
        text(ax, x + 4.5, y0 + 4.8, f"{label}\n.zip", size=7.4, ha="center", linespacing=1.1, z=4)
    card(ax, 1.5, 0.6, 157.0, 7.8, fc=GREY_L, ec="none", r=1.0)
    text(ax, 3.0, 5.8, "Monitor:  tail -f <base>/logs/dialdet_compare4_coco100_<jobid>.out  and  .err        "
         "Panels: <base>/outputs/dialdet_compare4_coco100/RUN_<jobid>_<time>/COCO100/K<budget>/COMPARE4", size=7.9)
    text(ax, 3.0, 2.8, "Green: matched in the maximum class-consistent matching at IoU .5;  red: duplicate or false "
         "positive;  grey: inside an ignore region.  Top-k: TP gain of DIAL-Det over native, then fewer FP + DUP.",
         size=7.9, color=INK2)
    save(fig, "fig19_qualitative_pipeline")


# ----------------------------------------------------------------------------
# Decoders compared: catalogue and the Arrhenius comparison job
# ----------------------------------------------------------------------------
CATALOGUE = [
    ("native scores", "rank and suppress with the detector's own scores", GREY, GREY_L, [
        ("Greedy NMS", "", "keep $i$ unless a kept box of its class\nhas IoU above $t$",
         "$t\\in$ {.30, …, .85} (12) × floor {$10^{-3}$, .05} (2)"),
        ("Soft-NMS", "re-scores", "$s_j \\leftarrow s_j\\,e^{-\\mathrm{IoU}^2/\\sigma}$ for every kept box;\nrank by the decayed score",
         "$\\sigma\\in$ {.1, …, .8} (8) × floor {$10^{-3}$, .01, .05} (3)"),
        ("DIoU-NMS", "", "suppress when $\\mathrm{IoU}-(\\rho^2/c^2)^{\\beta}\\geq t$:\ndistant centres survive overlap",
         "$t\\in$ {.30, …, .85} (12) × $\\beta\\in$ {.6, 1} (2)"),
        ("CP-Cluster", "re-scores", "two message rounds: $+$ weaker friends (IoU $>\\theta_n$),\n$-$ one stronger neighbour (IoU $>\\theta$)",
         "$\\theta\\in$ {.40, …, .65} (6) × $\\theta_n\\in$ {.75, …, .90} (4)")]),
    ("method's own evidence", "a calibrator, a network, spatial context or appearance", VIOLET, VIOLET_L, [
        ("IoU-aware calibration", "fitted · re-scores",
         "dependent Beta calibration of $(s,\\,1-\\max\\,\\mathrm{IoU}_{\\mathrm{stronger}})$,\nBrier fit on the train split; keep $\\hat p\\geq t$",
         "$t\\in$ {0, .025, …, .575} (24)"),
        ("Seq2Seq-NMS", "fitted · re-scores",
         "attention over a class's candidates (geometry, score,\nappearance, IoU bias) scores one box per object",
         "$t\\in$ {0, .025, …, .575} (24)"),
        ("ASA-NMS", "", "suppress $j$ when $s_j\\,e^{-D_{mj}/(\\gamma\\,\\mathrm{diag}_m)}\\geq 1-e^{-\\alpha s_m}$,\n$D$: summed corner distances",
         "$\\gamma\\in$ {.05, …, .175} (6) × $\\alpha\\in$ {.05, …, .20} (4)"),
        ("Appearance QUBO", "", "max $\\sum w_u s_i x_i-\\sum s_is_j(w_o\\mathrm{IoU}+w_s\\mathrm{IoM})\\,g_{ij}x_ix_j$,\n$g$: appearance gate; exact per component",
         "$w_u$ (4) × $w_o$ (3) × $w_a$ (2),  $w_s=1-w_u-w_o$")]),
    ("our (q, r)", "the same learned evidence as DIAL-Det", AMBER, AMBER_L, [
        ("Local rule L", "", "keep in decreasing $q$ while $r$ to every kept box\nstays below $t$; also the numerical fallback",
         "$t\\in$ {.300, .325, …, .875} (24)"),
        ("ASA-NMS*", "", "the ASA rule with similarity $r^{\\,0.1/\\gamma}$\nand unary $q$",
         "$\\gamma$ (6) × $\\alpha$ (4), as ASA-NMS"),
        ("DPP-MAP*", "", "greedy MAP of $\\log\\det L_S$, $L=\\zeta\\,\\mathrm{diag}(q)R_+\\mathrm{diag}(q)$,\n$|S|\\leq K$, incremental Cholesky",
         "$\\zeta$ (8, log-spaced) × ridge {$10^{-4}$, $10^{-3}$, $10^{-2}$} (3)")]),
    ("allocators on (q, r)", "objective $F$ with the identity mass", TEAL, TEAL_L, [
        ("Greedy G", "", "add the best positive marginal of $F$\nuntil $K$ boxes or no positive gain",
         "fixed constants $(\\rho,\\eta,\\lambda,p,\\theta)$"),
        ("DIAL-Det S", "certified", "Algorithm 1 on $F$: enumeration, beam, LP bounds,\nmax-plus DP; checked gap $g_F$",
         "fixed constants $(\\rho,\\eta,\\lambda,p,\\theta)$")]),
]


def fig20_decoder_catalogue():
    height, gap_y, top = 15.0, 1.1, 81.1
    fig, ax = canvas(16, top / 10, 160, top)
    text(ax, 1.5, top - 1.9, "Thirteen methods on one frozen candidate pool: the eleven comparison decoders of Table 2, "
         "greedy G and DIAL-Det S", size=11, weight="semibold")
    text(ax, 1.5, top - 5.0, "dialdet/decoders.py and dialdet/learned_decoders.py; tune-decoders scores 24 development "
         "configurations (Table E2) for every decoder", size=8.6, color=INK2)
    width, gap = 38.2, 1.7
    first = top - 16.6
    for column, (group, subtitle, color, fill, entries) in enumerate(CATALOGUE):
        x = 1.5 + column * (width + gap)
        card(ax, x, top - 14.8, width, 7.4, fc=color, ec="none", r=1.0)
        text(ax, x + 1.5, top - 9.6, group, size=10, color="white", weight="semibold")
        text(ax, x + 1.5, top - 12.7, subtitle, size=7.6, color="white")
        for row, (name, tag, rule, grid) in enumerate(entries):
            y = first - (row + 1) * height - row * gap_y
            ours = name == "DIAL-Det S"
            card(ax, x, y, width, height, fc=fill, ec=color, lw=1.6 if ours else 0.9, r=1.0)
            text(ax, x + 1.5, y + height - 2.8, name, size=9.4, weight="semibold")
            if tag:
                text(ax, x + width - 1.4, y + height - 2.8, tag, size=7.0, color=color, ha="right", weight="semibold")
            text(ax, x + 1.5, y + height - 5.4, rule, size=7.4, va="top", linespacing=1.5)
            ax.plot([x + 1.5, x + width - 1.5], [y + 4.2, y + 4.2], color="white", lw=1.2, zorder=6)
            text(ax, x + 1.5, y + 2.1, grid, size=7.0, color=INK2)
    x0, y0 = 1.5 + 2 * (width + gap), first - 4 * height - 3 * gap_y
    card(ax, x0, y0, 2 * width + gap, height, fc=GREY_L, ec="none", r=1.0)
    text(ax, x0 + 1.5, y0 + height - 2.8, "Two output tracks for every method", size=9.4, weight="semibold")
    lines = ["membership:  the method chooses the members; native detector scores are restored  "
             "(evaluate --track membership)",
             "own scores:  the same members with each method's output scores; DIAL-Det reports $q$  "
             "(evaluate --track complete)",
             "Re-scoring methods rank by their own scores for the cap $K$; the two fitted decoders learn on the "
             "train split and are tuned on its development split."]
    for k, line in enumerate(lines):
        text(ax, x0 + 1.5, y0 + height - 6.4 - 3.0 * k, line, size=7.3, color=INK if k < 2 else INK2)
    save(fig, "fig20_decoder_catalogue")


def fig21_comparison_job():
    fig, ax = canvas(16, 4.9, 160, 49)
    text(ax, 1.5, 47.2, "Decoder comparison on Arrhenius: one job, six chained stages "
         "(comparison/dialdet_decoders_arrhenius.sh)", size=10.5, weight="semibold")
    y0, h = 14.0, 28.5
    stages = [("1  frozen pool", "export the detector's\ncandidates, or reuse\nPOOL_MANIFEST;\nvalidate", 16.0, GREY_L, AXIS),
              ("2  halves", "make-crossfit: two\nhalves, each with\ntrain, dev and audit\nroles", 16.0, GREY_L, AXIS),
              ("3  per encoder seed and half  (pipeline --decoders all)", None, 60.0, TEAL_L, TEAL),
              ("4  union", "merge-crossfit, then\nevaluate both tracks:\nmembership and\nown scores", 18.5, AMBER_L, AMBER),
              ("5  statistics", "DIAL-Det − each\nmethod, every $K$\nand metric; Holm\nin decoder-report", 18.5, VIOLET_L, VIOLET),
              ("6  pack", "COMPARISON.md,\n<tag>_minimal.zip,\n<tag>_full.zip", 15.0, GREY_L, AXIS)]
    x = 1.5
    for k, (title, body, w, fc, ec) in enumerate(stages):
        card(ax, x, y0, w, h, fc=fc, ec=ec, lw=1.3 if body is None else 1.2, r=1.2)
        text(ax, x + 1.3, y0 + h - 2.9, title, size=9.0, weight="semibold")
        if body is None:
            steps = [("train", "evidence\nencoder\n$(q, r)$"), ("fit-decoders", "IoU-aware\ncalibration,\nSeq2Seq-NMS"),
                     ("tune-decoders", "11 × 24 dev\nconfigurations\nat $K$ = 100"),
                     ("infer", "13 methods\nat every $K$,\ncertificates"), ("evaluate", "membership\ntrack of\nthe half")]
            for n, (name, detail) in enumerate(steps):
                sx = x + 1.4 + n * 11.6
                card(ax, sx, y0 + 2.4, 10.2, 19.6, fc="white", ec=TEAL, lw=0.9, r=0.8, z=3)
                text(ax, sx + 5.1, y0 + 19.2, name, size=7.5, ha="center", weight="semibold", z=4)
                text(ax, sx + 5.1, y0 + 10.8, detail, size=7.0, ha="center", linespacing=1.35, z=4)
                if n < len(steps) - 1:
                    arrow(ax, (sx + 10.3, y0 + 12.2), (sx + 11.5, y0 + 12.2), lw=1.0, ms=8, z=5)
        else:
            text(ax, x + 1.3, y0 + h - 6.2, body, size=7.6, va="top", linespacing=1.4)
        if k < len(stages) - 1:
            arrow(ax, (x + w + 0.3, y0 + h / 2), (x + w + 2.3, y0 + h / 2), lw=1.4, ms=11)
        x += w + 2.6
    card(ax, 1.5, 1.0, 157.0, 10.6, fc=GREY_L, ec="none", r=1.0)
    text(ax, 3.0, 8.7, "sbatch comparison/dialdet_decoders_arrhenius.sh        Monitor:  tail -f "
         "<base>/logs/dialdet_decoders_<jobid>.out  and  .err", size=8.0)
    text(ax, 3.0, 5.6, "Seeds 1–5 × two halves; budgets 100 and 10; DATASET=coco or crowdhuman.  Resubmitting with the "
         "same RUN_NAME resumes after the last completed stage.", size=8.0, color=INK2)
    text(ax, 3.0, 2.6, "Outputs: <base>/outputs/dialdet_decoders_<dataset>/<RUN_NAME>/report/COMPARISON.md and the two zip "
         "files in <base>/outputs", size=8.0, color=INK2)
    save(fig, "fig21_comparison_job")


# ----------------------------------------------------------------------------
# Data roles in every setting
# ----------------------------------------------------------------------------
ROLE_COLOURS = {"fit": (TEAL, TEAL_L), "dev": (AMBER, AMBER_L), "cal": (VIOLET, VIOLET_L), "audit": (RED, RED_L),
                "det": (GREY_D, GREY_L), "none": (AXIS, "white")}
ROLE_MATRIX = [
    ("detector training", [("det", "deployed: all 15,000 train\nfolds: 11,250 each"), ("det", "8,000 replicate\nimages"),
                           ("none", "public checkpoint,\nalready trained")]),
    ("encoder fitting", [("fit", "fit: 13,000 train\n(out-of-fold candidates)"), ("fit", "fit: the 8,000\nreplicate images"),
                         ("fit", "train of the opposite\nhalf (COCO 2,000)")]),
    ("epoch selection", [("dev", "dev: 2,000 train,\n500 per fold"), ("dev", "dev: the focal\n2,000"),
                         ("dev", "dev of the opposite\nhalf (COCO 500)")]),
    ("temperature", [("dev", "dev"), ("dev", "dev"), ("dev", "dev of the opposite half")]),
    ("local-rule tuning", [("dev", "dev, AP at $K$ = 100"), ("dev", "dev, AP at $K$ = 100"), ("dev", "dev, AP at $K$ = 100")]),
    ("decoder tuning", [("dev", "dev, 24 configurations"), ("dev", "dev, 24 configurations"),
                        ("dev", "dev, 24 configurations")]),
    ("$(\\rho,\\lambda)$ selection", [("cal", "dev AP among the\nconfigs feasible on cal."), ("none", "deployed constants"),
                                    ("none", "deployed constants")]),
    ("risk bounds", [("cal", "calibration: 2,000 val"), ("none", "none"), ("none", "none")]),
    ("final metrics", [("audit", "audit: 2,370 val"), ("audit", "audit: the focal 2,370"),
                       ("audit", "both audit halves:\nthe whole split")]),
]


def _segments(ax, x, y, w, h, parts, total, size=7.0):
    start = x
    for count, key, label in parts:
        width = w * count / total
        edge, fill = ROLE_COLOURS[key]
        ax.add_patch(Rectangle((start, y), width, h, facecolor=fill, edgecolor=edge, lw=1.0, zorder=3))
        if label:
            text(ax, start + width / 2, y + h / 2, label, size=size, ha="center", z=5)
        start += width


def fig22_data_roles():
    fig, ax = canvas(16, 10.2, 160, 102)
    text(ax, 1.5, 100.2, "Which images serve which purpose, in every setting", size=11.5, weight="semibold")
    text(ax, 1.5, 97.0, "configs/data_roles.json states the rules; make-roles writes the image-ID lists from the official "
         "annotation files; no image serves two populations of one encoder fit", size=8.6, color=INK2)
    x0, label_w, col_w, row_h, top = 1.5, 17.0, 17.4, 7.5, 92.5
    columns = ["CrowdHuman focal", "8k replicate", "public checkpoints,\nhalf $f$"]
    for k, name in enumerate(columns):
        text(ax, x0 + label_w + k * col_w + col_w / 2, top - 0.6, name, size=8.4, ha="center", weight="semibold",
             linespacing=1.2)
    text(ax, x0, top - 0.6, "(a)  use", size=9.2, weight="semibold")
    for row, (use, cells) in enumerate(ROLE_MATRIX):
        y = top - 4.6 - (row + 1) * row_h
        text(ax, x0, y + row_h / 2 - 0.3, use, size=8.2)
        for k, (key, label) in enumerate(cells):
            edge, fill = ROLE_COLOURS[key]
            card(ax, x0 + label_w + k * col_w + 0.4, y + 0.5, col_w - 0.8, row_h - 1.0, fc=fill, ec=edge,
                 lw=1.0, r=0.8, ls="--" if key == "none" else "-")
            text(ax, x0 + label_w + k * col_w + col_w / 2, y + row_h / 2 - 0.25, label, size=6.9, ha="center",
                 linespacing=1.25, color=INK2 if key == "none" else INK)
    legend_y = top - 4.6 - 9 * row_h - 3.6
    for k, (key, name) in enumerate([("fit", "fit"), ("dev", "development"), ("cal", "calibration"), ("audit", "audit"),
                                     ("det", "detector training")]):
        edge, fill = ROLE_COLOURS[key]
        lx = x0 + k * 13.6
        card(ax, lx, legend_y - 1.1, 3.0, 2.2, fc=fill, ec=edge, lw=1.0, r=0.4)
        text(ax, lx + 3.8, legend_y, name, size=7.6)

    bx, bw = 75.0, 83.5
    text(ax, bx, top - 0.6, "(b)  CrowdHuman focal and 8k replicate", size=9.2, weight="semibold")
    text(ax, bx, top - 4.4, "annotation_train.odgt: 15,000 images, permuted with stream (seed, 0) into four folds",
         size=7.6, color=INK2)
    for fold in range(4):
        fx = bx + fold * bw / 4
        text(ax, fx + bw / 8, top - 7.0, f"fold {fold}: 3,750", size=7.0, ha="center", weight="semibold")
        _segments(ax, fx, top - 13.2, bw / 4, 4.6, [(500, "dev", ""), (3250, "fit", "fit 3,250")], 3750)
    text(ax, bx, top - 15.2, "dev = 500 per fold, stream (seed, 1, k); candidates of fold k come from the detector "
         "trained on the other three folds", size=6.9, color=INK2)
    ax.add_patch(Rectangle((bx, top - 20.6), bw * 8000 / 15000, 3.4, facecolor="white", edgecolor=TEAL, lw=1.3,
                           ls=(0, (4, 2)), zorder=3))
    text(ax, bx + bw * 4000 / 15000, top - 18.9, "8k replicate: 8,000 of the 13,000 fit images, stream (seed, 3)",
         size=7.0, ha="center", z=5)
    text(ax, bx + bw * 8000 / 15000 + 1.2, top - 18.9, "→ its detector and encoder; dev and audit as focal",
         size=7.0, color=INK2)
    text(ax, bx, top - 23.6, "annotation_val.odgt: 4,370 images, stream (seed, 2); candidates from the deployed detector",
         size=7.6, color=INK2)
    _segments(ax, bx, top - 30.6, bw, 4.6, [(2000, "cal", "calibration 2,000: risk bounds only"),
                                           (2370, "audit", "audit 2,370: every reported number")], 4370)
    for start, count, label in ((0, 400, "HP 400"), (2000, 474, "HP 474")):
        ax.add_patch(Rectangle((bx + bw * start / 4370, top - 30.6), bw * count / 4370, 4.6, facecolor="none",
                               edgecolor=INK2, hatch="////", lw=0, zorder=4))
        text(ax, bx + bw * (start + count / 2) / 4370, top - 32.4, label, size=6.4, ha="center", color=INK2)

    text(ax, bx, top - 37.6, "(c)  public checkpoints: halves of the evaluation split, seed 20261022, "
         "dev = 20% of the fitting half", size=9.2, weight="semibold")
    datasets = [("COCO val2017", 5000, 2500, 500), ("CrowdHuman val", 4370, 2185, 437), ("CityPersons val", 500, 250, 50)]
    y = top - 45.2
    for name, total, half, dev in datasets:
        text(ax, bx, y + 3.4, f"{name}: {total:,} images", size=7.6, weight="semibold")
        for fold in range(2):
            fy = y - 1.6 - fold * 3.9
            fit = half - dev
            parts = ([(half, "audit", f"audit {half:,}"), (dev, "dev", f"dev {dev:,}"), (fit, "fit", f"fit {fit:,}")]
                     if fold == 0 else
                     [(dev, "dev", f"dev {dev:,}"), (fit, "fit", f"fit {fit:,}"), (half, "audit", f"audit {half:,}")])
            text(ax, bx + 0.2, fy + 1.5, f"fold {fold}", size=6.8, color=INK2)
            _segments(ax, bx + 8.0, fy, bw - 8.0, 3.0, parts, 2 * half, size=6.6)
        y -= 11.0
    text(ax, bx, y + 3.2, "Each image is audited once per encoder seed; metrics are computed on the union; COCO-HP is the top "
         "1,000 by $H$ of the Faster R-CNN pool.", size=7.2, color=INK2)

    steps = [("configs/data_roles.json", "rules, seeds, counts,\nsixteen settings"),
             ("make-roles", "official annotation files\n→ one list per role"),
             ("<protocol>/<role>.txt", "image IDs, exporter order;\nROLES.json: SHA-256s, checks"),
             ("apply-roles", "frozen candidate pools\n→ role manifests"),
             ("pipeline", "train, tune, infer,\nevaluate"),
             ("verify-roles", "run populations equal the\nlists → ROLES_CHECK.json")]
    sx, sw = 1.5, 24.4
    for k, (title, body) in enumerate(steps):
        card(ax, sx + k * (sw + 2.1), 1.2, sw, 9.6, fc=GREY_L if k % 2 == 0 else "white", ec=AXIS, lw=1.0, r=0.9)
        text(ax, sx + k * (sw + 2.1) + 1.1, 8.3, title, size=8.0, weight="semibold")
        text(ax, sx + k * (sw + 2.1) + 1.1, 5.9, body, size=6.9, va="top", color=INK2, linespacing=1.3)
        if k < len(steps) - 1:
            arrow(ax, (sx + k * (sw + 2.1) + sw + 0.15, 6.0), (sx + (k + 1) * (sw + 2.1) - 0.15, 6.0), lw=1.1, ms=8)
    save(fig, "fig22_data_roles")


# ----------------------------------------------------------------------------
# Qualitative gallery: annotated compare4 strips
# ----------------------------------------------------------------------------
QUAL = OUT / "qualitative"
QUAL_ORDER = ["000000075612", "000000470779", "000000524850", "000000511599", "000000507797", "000000171190",
              "000000085157"]
QUAL_CALLOUTS = {
    "000000075612": [(1, (128, 152, 240, 262), (0, 1, 2, 3)), (2, (455, 276, 639, 479), (0, 1, 2, 3))],
    "000000470779": [(1, (268, 113, 488, 350), (2, 3)), (2, (351, 34, 436, 337), (0,)), (3, (396, 339, 536, 479), (0,))],
}
PANEL_TITLES = ["(a)  Native", "(b)  Local rule L", "(c)  Greedy G", "(d)  DIAL-Det S"]


def _panels(path):
    from PIL import Image
    with Image.open(path) as opened:
        strip = np.asarray(opened.convert("RGB"))
    width = strip.shape[1]
    panel = (width - 30) // 4
    return strip, panel, [strip[:, k * (panel + 10):k * (panel + 10) + panel] for k in range(4)]


def _groups(panels):
    groups, labels = [], []
    for panel in panels:
        for index, reference in enumerate(groups):
            if np.array_equal(panel, reference):
                labels.append(index)
                break
        else:
            groups.append(panel)
            labels.append(len(groups) - 1)
    return labels


def gallery_examples():
    for name in QUAL_ORDER:
        strip, pw, panels = _panels(QUAL / "source" / f"{name}__compare4.png")
        labels = _groups(panels)
        height, width = strip.shape[:2]
        margin, header = 16, 112
        canvas_w, canvas_h = width + 2 * margin, height + header + margin
        fig = plt.figure(figsize=(canvas_w / 100, canvas_h / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, canvas_w)
        ax.set_ylim(canvas_h, 0)
        ax.axis("off")
        ax.imshow(strip, extent=(margin, margin + width, header + height, header), interpolation="nearest", zorder=1)
        ax.text(margin, 26, f"COCO {name}", fontsize=17, weight="semibold", color=INK, va="center")
        chips = [("#00ff00", "-", "matched"), ("#ff0000", "-", "unmatched")]
        if name in QUAL_CALLOUTS:
            chips.append((AMBER, (0, (3, 2)), "callout"))
        cx = canvas_w - margin - 210 * len(chips) - 10
        for color, ls, label in chips:
            ax.add_patch(Rectangle((cx, 16), 34, 20, fill=False, ec=color, lw=3, ls=ls, zorder=3))
            ax.text(cx + 44, 26, label, fontsize=12.5, color=INK2, va="center")
            cx += 210
        for k, title in enumerate(PANEL_TITLES):
            x_mid = margin + k * (pw + 10) + pw / 2
            ax.text(x_mid, 60, title, fontsize=15, ha="center", va="center", color=TEAL if k == 3 else INK,
                    weight="semibold")
        start = 0
        while start < 4:
            end = start
            while end + 1 < 4 and labels[end + 1] == labels[start]:
                end += 1
            if end > start:
                x0 = margin + start * (pw + 10) + 14
                x1 = margin + end * (pw + 10) + pw - 14
                ax.plot([x0, x0, x1, x1], [101, 93, 93, 101], color=INK2, lw=1.6, zorder=3)
                ax.text((x0 + x1) / 2, 93, "  identical reports  ", fontsize=11, color=INK2, ha="center", va="center",
                        backgroundcolor="white", zorder=4)
            start = end + 1
        for number, (x0, y0, x1, y1), which in QUAL_CALLOUTS.get(name, []):
            for k in which:
                ox, oy = margin + k * (pw + 10), header
                for lw, color, ls in ((4.2, "white", "-"), (2.6, AMBER, (0, (4, 3)))):
                    ax.add_patch(Rectangle((ox + x0, oy + y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=lw, ls=ls,
                                           zorder=5))
                bx, by = ox + max(x0, 16), oy + max(y0, 16)
                ax.add_patch(Circle((bx, by), 13, fc=AMBER, ec="white", lw=2.0, zorder=6))
                ax.text(bx, by + 0.5, str(number), fontsize=11.5, color="white", ha="center", va="center",
                        weight="bold", zorder=7)
        path = QUAL / f"{name}_annotated.jpg"
        fig.savefig(path, dpi=100, pil_kwargs={"quality": 90, "optimize": True, "subsampling": 0})
        plt.close(fig)
        print(f"[FIG] {path.relative_to(ROOT)}  groups={labels}")


def gallery_guide():
    rows = []
    for name in QUAL_ORDER:
        _, _, panels = _panels(QUAL / "source" / f"{name}__compare4.png")
        rows.append((name, _groups(panels)))
    fig = plt.figure(figsize=(15.5, 3.9))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.06)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.set_title("How to read the examples", loc="left")
    items = [("(a)  Native", "the detector's own decoder (NMS on native scores)"),
             ("(b)  Local rule L", "keep-below test on learned $r$, in decreasing $q$"),
             ("(c)  Greedy G", "greedy maximization of $F$ on the same evidence"),
             ("(d)  DIAL-Det S", "Algorithm 1: checked allocation of $F$")]
    for k, (name, desc) in enumerate(items):
        y = 34.5 - k * 6.6
        text(ax, 1, y, name, size=9.6, weight="semibold", color=TEAL if k == 3 else INK)
        text(ax, 23, y, desc, size=8.8, color=INK)
    for k, (color, label) in enumerate((("#00ff00", "matched to an annotated object"), ("#ff0000", "unmatched report"),
                                        (AMBER, "callout explained below the image"))):
        x = 1 + k * 33
        ax.add_patch(Rectangle((x, 4.2), 3.6, 3.0, fill=False, ec=color, lw=2.4,
                               ls=(0, (3, 2)) if color == AMBER else "-"))
        text(ax, x + 5.0, 5.7, label, size=8.4, color=INK2)
    text(ax, 1, 0.6, "Every panel draws from the same frozen candidates with native boxes and scores; only "
         "membership differs.", size=8.2, color=INK2)
    ax = fig.add_subplot(grid[1])
    shades = [GREY_L, TEAL_M, AMBER_M, VIOLET_M]
    letters = "ABCD"
    for r_index, (name, groups) in enumerate(rows):
        y = len(rows) - 1 - r_index
        for c_index, g in enumerate(groups):
            ax.add_patch(Rectangle((c_index + 0.06, y + 0.08), 0.88, 0.84, fc=shades[g], ec="white", lw=1.5))
            ax.text(c_index + 0.5, y + 0.5, letters[g], ha="center", va="center", fontsize=8.6, color=INK)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, len(rows))
    ax.set_xticks(np.arange(4) + 0.5, ["(a) native", "(b) L", "(c) G", "(d) S"], fontsize=8.4)
    ax.set_yticks(np.arange(len(rows)) + 0.5, [name for name, _ in rows][::-1], fontsize=8.2)
    ax.tick_params(axis="x", labeltop=True, labelbottom=False)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Same letter = pixel-identical reports (computed from the images)", loc="left", fontsize=9.6)
    save(fig, "qualitative/how_to_read")


def fig23_detectors():
    fig, ax = canvas(16, 7.6, 160, 76)
    text(ax, 1.5, 74.0, "Detectors of the sixteen settings and their frozen candidate pools", size=11.5, weight="semibold")
    text(ax, 1.5, 70.9, "configs/detectors.json holds one export preset per detector; every framework writes the same "
         "candidate contract, checked image by image against the detector's own detections", size=8.6, color=INK2)
    frameworks = [
        ("torchvision", "export-coco · export-crowdhuman · export-citypersons", GREY_D, GREY_L,
         "COCO Faster R-CNN and its HP stratum · CrowdHuman R50-FPN focal and 8k · CityPersons R50-FPN",
         "RoI head output before the final class-wise NMS; RPN unchanged",
         "spatial mean of the proposal's RoIAlign output", "class-wise NMS, IoU .5, 100 detections"),
        ("Ultralytics", "export-candidates", TEAL, TEAL_L,
         "COCO YOLOv8n · YOLOv12-L · YOLO26s one-to-many head · YOLO26s one-to-one head",
         "both branches of the chosen head on the pyramid maps entering it",
         "RoIAlign mean on the anchor's pyramid level, in that level's channel block",
         "one-to-many: NMS, IoU .7, 300 detections; one-to-one: top-K"),
        ("D-FINE, DEIM, DEIMv2 codebases", "export-candidates", AMBER, AMBER_L,
         "COCO D-FINE-L · DEIM-L · DEIMv2-S",
         "pred_logits and pred_boxes of the final decoder layer; validation transforms of the configuration",
         "final decoder query, the input of the layer that gives pred_logits", "top-K of the postprocessor"),
        ("mmdetection 3.x", "export-candidates", VIOLET, VIOLET_L,
         "COCO DINO-R50 · CrowdHuman DINO-R50, DDQ-DETR, CrowdDet",
         "arguments of the head's predict_by_feat, the tensors its own post-processing receives",
         "DETR heads: final decoder query; RoI heads: RoI extractor mean",
         "top-K; class-wise NMS; Set-NMS over proposal sets for CrowdDet"),
    ]
    top, height, gap = 64.6, 11.0, 1.15
    for k, (name, command, edge, fill, settings, tap, feature, native) in enumerate(frameworks):
        y = top - k * (height + gap) - height
        card(ax, 1.5, y, 60.0, height, fc=fill, ec=edge, lw=1.2, r=1.0)
        text(ax, 2.8, y + height - 1.8, name, size=8.8, weight="semibold")
        text(ax, 60.2, y + height - 1.8, command, size=7.2, ha="right", color=INK2)
        text(ax, 2.8, y + height - 4.1, settings, size=7.3, weight="medium")
        for n, (label, value) in enumerate((("tap", tap), ("feature", feature), ("native", native))):
            text(ax, 2.8, y + height - 6.1 - 1.75 * n, label, size=6.9, color=edge, weight="semibold")
            text(ax, 9.6, y + height - 6.1 - 1.75 * n, value, size=6.9)
    card(ax, 65.0, 53.6, 38.0, 11.0, fc=GREY_L, ec=GREY_D, lw=1.2, r=1.0)
    text(ax, 66.3, 62.8, "train-detector", size=8.8, weight="semibold")
    text(ax, 101.7, 62.8, "configs/detector_training.json", size=7.0, ha="right", color=INK2)
    text(ax, 66.3, 60.3, "the R50-FPN export-crowdhuman builds, on the role lists:", size=7.2)
    text(ax, 66.3, 58.4, "deployed on 15,000 train → exports the 4,370 val images", size=7.0)
    text(ax, 66.3, 56.6, "fold k on 11,250 → exports its 3,750 out-of-fold images", size=7.0)
    text(ax, 66.3, 54.8, "8k on 8,000 → exports fit, dev and audit of the 8k set", size=7.0)
    arrow(ax, (65.0, 61.6), (61.7, 61.6), color=GREY_D, lw=1.3, ms=10)
    card(ax, 65.0, 28.9, 38.0, 22.6, fc="white", ec=INK, lw=1.4, r=1.2)
    text(ax, 66.3, 49.2, "candidate contract (Appendix B.1)", size=8.8, weight="semibold")
    lines = [("(id, b, c, s$_{det}$, f)", "source ID, box, class, native score, feature"),
             ("floor", "the detector's own score floor, strict >"),
             ("N ≤ 500", "kept by native score, then candidate ID"),
             ("id", "source index × classes + class index"),
             ("padding", "none; empty images stay empty"),
             ("recorded", "expansion, preprocessing, checkpoint and"),
             ("", "configuration SHA-256, native decoder")]
    for n, (key, value) in enumerate(lines):
        text(ax, 66.3, 46.3 - 2.35 * n, key, size=7.2, weight="semibold")
        text(ax, 77.0, 46.3 - 2.35 * n, value, size=7.2)
    card(ax, 65.0, 16.6, 38.0, 10.4, fc=RED_L, ec=RED, lw=1.2, r=1.0)
    text(ax, 66.3, 25.0, "checks on every image", size=8.8, weight="semibold")
    text(ax, 66.3, 22.5, "every own detection above the exported score", size=7.1)
    text(ax, 66.3, 20.8, "boundary is an exported candidate, else the export stops", size=7.1)
    text(ax, 66.3, 18.6, "the native decoder on the export is compared with the own detections", size=7.1, color=INK2)
    for k in range(4):
        y = 55.8 if k == 0 else top - k * (height + gap) - height / 2
        target = min(max(y, 31.0), 49.0)
        arrow(ax, (61.6, y), (64.8, target), color=frameworks[k][2], lw=1.2, ms=9, rad=0.0)
    arrow(ax, (84.0, 28.8), (84.0, 27.2), color=RED, lw=1.2, ms=9)
    outputs = [("frozen export", ["manifest.json, records/*.npz, EXPORT_CHECK.json",
                                  "SHA-256 of checkpoint, configuration and annotations in every record"], INK, GREY_L),
               ("apply-roles", ["role manifests from the lists of configs/data_roles.json:",
                                "fit, dev, calibration and audit of every setting"], TEAL, TEAL_L),
               ("pipeline", ["train, tune-local, tune-decoders, infer, evaluate:",
                             "encoder, eleven decoders, allocation and certificates"], AMBER, AMBER_L),
               ("native-report", ["native decoder through the dataset evaluator: Table 1's Native and $r_N$",
                                  "focal: candidates per image (Table F3) · HP: top fifth by attainable $H$"], VIOLET,
                VIOLET_L)]
    for k, (name, body, edge, fill) in enumerate(outputs):
        y = top - k * (height + gap) - height
        card(ax, 107.0, y, 48.0, height, fc=fill, ec=edge, lw=1.2, r=1.0)
        text(ax, 108.3, y + height - 2.2, name, size=8.8, weight="semibold")
        text(ax, 108.3, y + height - 5.3, body[0], size=7.1)
        text(ax, 108.3, y + height - 7.5, body[1], size=7.1, color=INK2)
        if k in (1, 2):
            arrow(ax, (131.0, y + height + gap + 0.05), (131.0, y + height + 0.15), color=edge, lw=1.2, ms=9)
    arrow(ax, (103.2, 40.2), (106.8, 59.1), color=INK, lw=1.3, ms=10, rad=-0.15)
    ax.plot([155.1, 157.6, 157.6], [59.1, 59.1, 22.9], color=VIOLET, lw=1.1, zorder=4, solid_capstyle="round")
    arrow(ax, (157.6, 22.9), (155.2, 22.9), color=VIOLET, lw=1.1, ms=9)
    stages = [("1  role lists", "make-roles, two\nCrowdHuman protocols"),
              ("2  train-detector", "deployed, fold 0–3, 8k;\nresumes after each epoch"),
              ("3  CrowdHuman exports", "fold, deployed and 8k\npools, apply-roles"),
              ("4  public exports", "every preset named in\nCHECKPOINTS"),
              ("5  native-report", "every export;\nNATIVE_SUMMARY.md"),
              ("6  pack", "<tag>_minimal.zip,\n<tag>_full.zip")]
    card(ax, 1.5, 1.0, 157.0, 13.4, fc=GREY_L, ec="none", r=1.0)
    text(ax, 2.8, 12.4, "detectors/dialdet_detectors_arrhenius.sh: one job, six chained stages", size=8.4,
         weight="semibold")
    text(ax, 157.2, 12.4, "Monitor:  tail -f <base>/logs/dialdet_detectors_<jobid>.out  and  .err", size=7.4,
         ha="right", color=INK2)
    width = 24.2
    for k, (name, body) in enumerate(stages):
        x = 2.8 + k * (width + 1.95)
        card(ax, x, 2.0, width, 8.4, fc="white", ec=AXIS, lw=1.0, r=0.8, z=3)
        text(ax, x + 1.0, 8.7, name, size=7.6, weight="semibold", z=4)
        text(ax, x + 1.0, 5.0, body, size=6.9, z=4, linespacing=1.35)
        if k < len(stages) - 1:
            arrow(ax, (x + width + 0.15, 6.2), (x + width + 1.8, 6.2), lw=1.1, ms=8, z=5)
    save(fig, "fig23_detectors")


FIGURES = {
    "fig01": fig01_overview, "fig02": fig02_regimes, "fig03": fig03_identity_mass, "fig04": fig04_encoder,
    "fig05": fig05_support, "fig06": fig06_objective, "fig07": fig07_admission, "fig08": fig08_exchange,
    "fig09": fig09_failures, "fig10": fig10_allocation_flow, "fig11": fig11_cardinality, "fig12": fig12_risk,
    "fig13": fig13_data_roles, "fig14": fig14_settings, "fig15": fig15_decoders, "fig16": fig16_budgets,
    "fig17": fig17_mechanisms, "fig18": fig18_cost, "fig19": fig19_qualitative_pipeline,
    "fig20": fig20_decoder_catalogue, "fig21": fig21_comparison_job, "fig22": fig22_data_roles,
    "fig23": fig23_detectors,
    "gallery": gallery_examples, "guide": gallery_guide,
}


RESULT_FIGURES = ("fig12", "fig14", "fig15", "fig16", "fig17", "fig18")


def _value(value, default=None):
    return default if value is None else value


def apply_values(path):
    global MEASURED, SELECTED_POLICY, FEASIBLE, REGRESSION, PAPER_TABLE1, PAPER_TABLE2, PAPER_F5, PAPER_F1
    global PAPER_F2_STATUS, PAPER_F2_OTHER
    global PAPER_F3_STAGES, PAPER_F3_TOTAL, PAPER_F4, PAPER_FACTORIAL, PAPER_ORACLE, PAPER_CLONE_B8, PAPER_P90_LOGMASS
    import json
    values = json.loads(Path(path).read_text())
    MEASURED = True
    REGRESSION = values.get("regression")
    names = {"coco": "COCO", "crowdhuman": "CrowdHuman", "citypersons": "CityPersons"}
    rows = []
    for row in values["table1"]["rows"]:
        top, low = row["budgets"].get("100", {}), row["budgets"].get("10", {})
        rows.append((names.get(row["dataset"], row["dataset"]), row["label"], row["one_to_one"], _value(row.get("r_N"), 0.),
                     _value(row.get("native"), 0.), top.get("L", 0.), top.get("S", 0.), top.get("delta", 0.),
                     _value(top.get("half_width"), 0.), bool(top.get("survives_holm")), low.get("delta", 0.),
                     bool(low.get("survives_holm"))))
    PAPER_TABLE1 = rows
    table2 = values.get("table2")
    if table2:
        from dialdet.tables import load_specification
        spec = load_specification()
        PAPER_TABLE2 = [(info["group"], info["label"], table2["rows"][m].get("AP50"), table2["rows"][m].get("own"),
                         table2["rows"][m].get("MR-2"), table2["rows"][m].get("JI"), table2["rows"][m].get("ms"),
                         table2["rows"][m].get("COCO v8n"), table2["rows"][m].get("COCO FR"))
                        for m, info in spec["table2"]["methods"].items() if m in table2["rows"]]
    diagnostics = values.get("diagnostics") or {}
    budgets = diagnostics.get("budgets") or {}
    settings = {row["key"]: row for row in values["settings"]}
    if budgets:
        ks = sorted(int(k) for k in budgets)
        focal, hp = settings.get("crowdhuman_r50_fpn_focal"), settings.get("coco_faster_rcnn_hp")
        PAPER_F5 = {"K": ks, **{key: [_value(budgets[str(k)][key], 0.) for k in ks]
                                for key in ("binding", "full", "admissions", "replacements", "replacement_share", "refill")},
                    "gain_crowdhuman_ap50": [focal["budgets"][str(k)]["delta"] if focal else 0. for k in ks],
                    "gain_coco_hp_ap": [hp["budgets"][str(k)]["delta"] if hp else 0. for k in ks]}
    risk = values.get("risk")
    if risk and risk.get("selected"):
        SELECTED_POLICY = (risk["selected"]["rho"], risk["selected"]["lam"])
        FEASIBLE = risk.get("n_feasible")
        audit = risk.get("audit", {})
        PAPER_F1 = [(label, risk[key]["n"], risk[key]["mean"], risk[key]["sample_variance"], risk[key]["upper"], target,
                     _value(audit.get(audit_key), 0.))
                    for label, key, target, audit_key in (("Waste, all", "waste", risk["targets"]["waste"], "waste"),
                                                          ("Shortfall, all", "shortfall", risk["targets"]["shortfall"], "shortfall"),
                                                          ("Shortfall, HP", "shortfall_hp", None, "shortfall_hp"))]
    certificates = diagnostics.get("certificates")
    if certificates:
        status = certificates["status"]
        PAPER_F2_STATUS = [(name, _value(status[key], 0.), f"{fmt(_value(status[key], 0.), 2)}%")
                           for name, key in (("rounded optimum", "rounded_optimum"), ("certified within gate", "certified"),
                                             ("uncertified, S returned", "uncertified"), ("fallback to L", "fallback"))]
        PAPER_F2_OTHER = {"exact_optimum_offline": round(certificates["offline_exact_solved_share"], 1) if certificates.get("offline_exact_solved_share") is not None else "N/A",
                          "miss_bound_nonvacuous": round(_value(certificates["miss_bound_nonvacuous"], 0.), 1),
                          "miss_bound_mean": certificates["miss_bound_mean"], "realized_misses_mean": certificates["realized_misses_mean"],
                          "uncertified_optimal": certificates["uncertified_optimal"]}
    work = diagnostics.get("workload")
    if work and work.get("stages_ms"):
        PAPER_F3_STAGES = [(name, work["stages_ms"].get(name, 0.)) for name in ("support", "encoder", "transfer", "allocation", "checking")]
        PAPER_F3_TOTAL = {"mean": work["total_ms"]["mean"], "p99": work["total_ms"]["p99"], "max": work["total_ms"]["max"],
                          "above_8ms": round(_value(work["above_soft_target"], 0.), 1),
                          "enumerated_candidates": round(_value(work["enumerated_candidates"], 0.)),
                          "enumerated_components": round(_value(work["enumerated_components"], 0.), 1)}
    identity = diagnostics.get("identity") or {}
    if identity:
        keys = ("pair_recall", "fragmentation", "bridging", "merges", "splits", "mass_robust")
        PAPER_F4 = {variant: {**{key: _value(identity[variant][key], 0.) for key in keys},
                              "logmass_p50": identity[variant]["log_mass_p50"], "logmass_p90": identity[variant]["log_mass_p90"]}
                    for variant in identity}
        if "full" in identity and "no_mass_loss" in identity:
            PAPER_P90_LOGMASS = {"with": identity["full"]["log_mass_p90"], "without": identity["no_mass_loss"]["log_mass_p90"]}
    mechanisms = values.get("mechanisms") or {}
    contrasts = {c["name"]: c for c in mechanisms.get("contrasts", [])}
    labels = (("objective", "full objective F\nover quadratic Q"), ("search", "Algorithm 1 search\nover greedy"),
              ("mass_loss", "mass loss,\nunder F"), ("mass_loss_quadratic", "mass loss,\nunder Q"), ("interaction", "interaction"))
    if all(name in contrasts for name, _ in labels):
        PAPER_FACTORIAL = [(label, contrasts[name]["estimate"], contrasts[name]["half_width"]) for name, label in labels]
    oracle = diagnostics.get("oracle") or {}
    if oracle:
        names = (("learned", "learned\nevidence"), ("quality", "oracle\nquality"), ("identity_support", "identity oracle\nin support"),
                 ("identity", "identity\noracle"), ("both", "both\noracles"), ("both_exact", "both +\nexact search"))
        misses = diagnostics.get("oracle_misses") or {}
        PAPER_ORACLE = [(label, misses[name] / 1000.) for name, label in names if misses.get(name) is not None]
    clone = values.get("clone") or {}
    if clone:
        PAPER_CLONE_B8 = [(entry["label"], entry["differences"].get("8", 0.)) for entry in clone.values()]


def main(argv):
    global OUT
    import argparse
    parser = argparse.ArgumentParser(description="Regenerate the DIAL-Det figures")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--values", help="tables.json written by make-tables; result figures use the measured values")
    parser.add_argument("--output", help="Folder for the regenerated figures")
    args = parser.parse_args(argv)
    if args.output:
        OUT = Path(args.output).resolve()
        OUT.mkdir(parents=True, exist_ok=True)
    if args.values:
        apply_values(args.values)
    else:
        check_paper_values()
    check_paper_examples()
    names = args.names or (list(RESULT_FIGURES) if args.values else list(FIGURES))
    for name in names:
        FIGURES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
