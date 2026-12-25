<h1 align="center">DIAL-Det</h1>
<h3 align="center">Learning identity mass for budgeted detection allocation</h3>

<p align="center">
<a href="docs/Dial_Det_appendices.pdf">Technical appendices (PDF)</a> ·
<a href="docs/METHOD.md">Method guide</a> ·
<a href="docs/figures/README.md">All figures</a> ·
<a href="#9--decoders-compared">Decoders compared</a> ·
<a href="#10--qualitative-examples">Qualitative examples</a> ·
<a href="qualitative/README.md">Compare4 export</a> ·
<a href="data_roles/README.md">Data roles</a> ·
<a href="detectors/README.md">Detectors</a> ·
<a href="docs/REVIEWER_GUIDE.md">Reviewer guide</a> ·
<a href="VALIDATION_REPORT.md">Validation</a> ·
<a href="README_ARRHENIUS.txt">Arrhenius</a> ·
<a href="LICENSE">All rights reserved</a>
</p>

<p align="center"><img src="docs/figures/fig01_overview.png" width="100%" alt="DIAL-Det pipeline: frozen candidates, support graph, evidence encoder, identity mass, checked allocation"></p>

**DIAL-Det turns the detector's last step into an allocation over identities.** A detector usually finds more objects than it may report: tracker slots, per-object processing and communication links cap the report at $K$ boxes per image. A keep-below overlap threshold fills that report without seeing the remaining budget or how many boxes already describe an object. DIAL-Det keeps the detector frozen, learns the **identity mass** of every candidate (a soft count of the boxes that describe its object) and spends the $K$ slots on distinct objects with an allocator whose optimality gap is checked on every image.

This repository is the reference implementation: frozen candidate export, the two-branch evidence network, mass-normalized allocation with an independent certificate checker, dataset evaluation, the compare4 qualitative export, and reproducible experiment workflows for workstations and the Arrhenius cluster.

<table>
<tr>
<td align="center"><b>16 / 16</b><br><sub>settings improved over the tuned local rule</sub></td>
<td align="center"><b>+.95 AP<sub>50</sub></b><br><sub>CrowdHuman focal, <i>K</i> = 100</sub></td>
<td align="center"><b>+1.45 AP<sub>50</sub></b><br><sub>same detector, <i>K</i> = 10</sub></td>
<td align="center"><b>11 / 11</b><br><sub>re-run decoders exceeded on shared candidates</sub></td>
<td align="center"><b>98.8%</b><br><sub>audit images certified or rounded optima</sub></td>
<td align="center"><b>3.65 ms</b><br><sub>mean decode time per image</sub></td>
</tr>
</table>
<p align="center"><sub>Measurements reported in the paper: Table 1, Table 2, Section 3 and Table F2 of the appendices.</sub></p>

## Contents

1. [What a decoder controls](#1--what-a-decoder-controls)
2. [Identity mass](#2--identity-mass)
3. [Evidence from frozen candidates](#3--evidence-from-frozen-candidates)
4. [One objective, two derived rules](#4--one-objective-two-derived-rules)
5. [Two failures beyond the bound](#5--two-failures-beyond-the-bound)
6. [Checked allocation](#6--checked-allocation)
7. [Risk control and data roles](#7--risk-control-and-data-roles)
8. [Results reported in the paper](#8--results-reported-in-the-paper)
9. [Decoders compared](#9--decoders-compared)
10. [Qualitative examples](#10--qualitative-examples)
11. [Using the code](#11--using-the-code)

## 1 · What a decoder controls

For frozen candidates $V$, non-ignored objects $G$ and a report $S$ with $|S|\le K$, let $H$, $C$ and $C_{ev}$ be maximum class-consistent matchings of $V$, of $S$, and the evaluator's score-ordered assignment, and $Q=\min(K,H)$. Every miss falls in exactly one term:

$$
|G|-C_{ev}=\underbrace{(|G|-H)}_{\text{candidate absence}}+\underbrace{(H-K)_+}_{\text{capacity loss}}+\underbrace{(Q-C)}_{\text{allocation shortfall}}+\underbrace{(C-C_{ev})}_{\text{evaluator assignment}} .
$$

A decoder acting on a fixed pool controls the allocation shortfall $Q-C$, and the term is large: on CrowdHuman, the native decoder of an R50-FPN detector leaves 2.85k attainable people unreported on the 2,370 audit images, nearly half of its 6.0k misses. The term arises from two decisions, one per budget regime.

<p align="center"><img src="docs/figures/fig02_budget_regimes.png" width="100%" alt="Ledger of Eq. 1, admission while slots remain, exchange when the report is full"></p>

While slots remain, a near-duplicate should take a slot only when it represents a distinct object. Once the report is full, $|S|=K=Q$ and $Q-C=|S|-C$: every retained duplicate costs exactly one attainable object, and Lemma C1 shows that it can be exchanged one for one for an additional match.

## 2 · Identity mass

Each candidate $u$ is a demand unit that asks to be covered once. With calibrated identity affinities $r_{ju}$, its identity mass

$$
d_u=\sum_j r_{ju}^{\,p},\qquad \mu_u=\frac1{d_u}
$$

counts the boxes that describe its object. Dividing coverage by the mass gives every identity total demand one, however many boxes describe it.

<p align="center"><img src="docs/figures/fig03_identity_mass.png" width="100%" alt="Normalized coverage gives one value per object; clone test"></p>

Under ideal identity blocks every optimum keeps at most one candidate per block, and a duplicate-free report has

$$
F(S)=(1+\eta)\,\mathbb E[C(S)]-\rho\,|S| ,
$$

so the budgeted optimum maximizes expected matches at a price $\rho/(1+\eta)$ per box, and adding a non-best duplicate lowers $F$ by at least $\rho$ (Proposition 1a). With a log-mass error $|e_u|\le\varepsilon$, every block demand stays in $[e^{-\varepsilon},e^{\varepsilon}]$ (Proposition 1b): multiplicity bias is set by mass error, not by duplicate count. The mass loss $\mathcal L_m$ trains exactly this quantity; it lowers the 90th-percentile log-mass error from .40 to .28. In the clone test, eight identical copies of one identity cost unnormalized coverage .97 AP<sub>50</sub> and DIAL-Det .06.

## 3 · Evidence from frozen candidates

Two sparse branches define the support. Overlap edges join same-class pairs with IoU ≥ .25. Rescue edges add the four nearest appearance neighbours inside a normalized centre-distance gate, which recovers boxes of one person that barely overlap.

<p align="center"><img src="docs/figures/fig05_support_graph.png" width="92%" alt="Overlap branch and rescue branch with the centre gate"></p>

Appearance, geometry, native score and class enter two residual graph-attention layers with per-branch attention and a learned gate. A quality head predicts the probability $q_i$ that candidate $i$ matches its object at the evaluator's IoU; a symmetric identity head predicts the probability $r_{ij}$ that $i$ and $j$ describe the same object.

<p align="center"><img src="docs/figures/fig04_evidence_encoder.png" width="100%" alt="Evidence encoder architecture with two branches, gate, quality head, identity head and identity mass"></p>

Pair losses order pairs; the mass loss calibrates their sum, which pair training leaves free because small per-pair errors accumulate over crowded neighbourhoods; the transitivity loss enforces the Fréchet bound of a transitive "same object" relation. The encoder never receives $K$, so evidence is computed once and reused for every budget.

| Component | Implemented contract |
|---|---|
| Overlap support | Same-class pairs at IoU $\ge0.25$ |
| Appearance rescue support | Top-four cosine neighbors inside center distance divided by mean box diagonal $\le2$; symmetric union and self-edges |
| Encoder | Appearance projected to 128 channels; geometry, native score and 16-channel class embedding; two residual graph-attention layers with four heads per branch and a learned gate |
| Quality | Ten nested probabilities for IoU $0.50,0.55,\ldots,0.95$; COCO uses their mean, IoU-0.50 tasks use the first |
| Identity | Symmetric pair head, $r_{ii}=1$ and $r_{ij}=0$ outside support; positive temperature fitted on development data |

## 4 · One objective, two derived rules

For quality $q_i$ and calibrated identity affinity $r_{ij}$, define

$$
s_{ij}=r_{ij}^{p},\qquad d_u=\sum_j s_{ju},\qquad
\widetilde r_{ij}=s_{ij}\mathbf{1}\{s_{ij}\ge\theta\}.
$$

Then choose $S\subseteq V$ with $|S|\le K$ to maximize

$$
F(S)=\sum_{i\in S}(q_i-\rho)
+\eta\sum_u\frac{\max_{i\in S}q_i\widetilde r_{iu}}{d_u}
-\lambda\sum_{\{i,j\}\subseteq S}\widetilde r_{ij}\min(q_i,q_j).
$$

**Mass uses every supported affinity before thresholding.** It stays fixed during search, splitting and swaps. The threshold applies to $r^p$, and the empty-set maximum is zero. The deployed constants $(\rho,\eta,\lambda,p,\theta)=(0.08,0.2,1.25,2,0.05)$ were chosen once on CrowdHuman development data and kept for all sixteen settings. $F$ is submodular, can be negative, and carries a cubic multilinear term, so no QUBO without auxiliary variables represents it.

<p align="center"><img src="docs/figures/fig06_objective.png" width="100%" alt="The three terms of the objective and the marginal gain of four candidates"></p>

**Admission (Proposition 2a).** Next to a kept box, a candidate is admitted exactly when its affinity lies below a closed-form cut-off $\bar r(q_j)$ that rises with its own quality: against a kept box of quality .9, a candidate of quality .85 is admitted below $r=.86$ and one of quality .10 below $r=.40$. Every constant threshold errs on at least one of them, and every $t\in(.40,.86)$, .5 included, on both. Across kept qualities and outside masses the cut-off moves by less than .02 for $q_j\ge.1$: admission is a threshold set by the candidate's own quality.

<p align="center"><img src="docs/figures/fig07_admission_rule.png" width="100%" alt="Exact admission cut-off against a constant threshold, the five branches, and nine kept-box settings"></p>

**Exchange (Proposition 2b).** Once the report is full, the near-duplicate that a free slot would admit is traded for the candidate the slot could hold. At $K=2$ with kept qualities .9 and .85, the swap boundary $r^\star(q_j)$ falls from .84 at $q_j=.1$ to .36 at $q_j=.7$ and stays within .22 of the expected-match boundary $1-q_j/q_{i'}$. A keep-below rule cannot see the slot's alternative use, so no threshold that ignores $q_j$ reproduces it (Corollary C1).

<p align="center"><img src="docs/figures/fig08_exchange_rule.png" width="100%" alt="Exact exchange boundary, its dependence on the near-duplicate quality, and the exchange gain"></p>

## 5 · Two failures beyond the bound

**Fragmentation.** When one person's boxes split into support components, each component becomes a separate block with a correct local mass: two fragments of one person (quality .9) are worth 2.00 at $K=2$, more than one of its boxes plus a distinct person of quality .85 (1.94). Rescue edges join the fragments, and the distinct person wins.

**Bridging.** Learned affinities need not be transitive. A candidate between two objects that share no affinity draws coverage from both and wins the only slot (.886 against .865). The transitivity loss enforces $r_{ik}\ge r_{ij}+r_{jk}-1$; with consistent affinities the object wins.

<p align="center"><img src="docs/figures/fig09_evidence_failures.png" width="100%" alt="Fragmentation and bridging examples with exact objective values"></p>

Rescue edges cut the fragmentation rate from 1.9 to .6%; the transitivity loss cuts bridging from 1.4 to .6% and false merges from 3.1 to 2.0% (Section 8, Figure 17).

## 6 · Checked allocation

Algorithm 1 splits the retained-affinity graph into components, enumerates components of at most 12 candidates, searches larger ones with a width-64 beam and improving swaps, bounds every component and size with an LP (coverage assignments, McCormick products, Boolean-quadric clique cuts, never set-packing rows) and combines components by max-plus dynamic programming over sizes $0,\dots,K$.

<p align="center"><img src="docs/figures/fig10_checked_allocation.png" width="100%" alt="Algorithm 1 flow and the status of every image"></p>

For the checked upper bound $B_\delta$ and the incumbent $L_\delta=F_\delta(S)$ on the grid $\delta=2^{-30}$,

$$
F^\star-F(S)\le g_F=B_\delta-L_\delta+2\epsilon_g,\qquad
\epsilon_g=\frac\delta2\left(K+N+\binom K2\right),
$$

with dual bounds enclosed by directed rounding and replayed by an independent checker. A report is a *rounded optimum* when the bounds agree, *certified* when $g_F\le1.5\%$ of $\max(B_\delta+\epsilon_g,1)$, and *uncertified* otherwise (it is still returned); a numerical-integrity failure returns the tuned local rule. Measured on $F$ itself, the gap separates search error from evidence error.

<p align="center"><img src="docs/figures/fig11_cardinality_curves.png" width="100%" alt="Per-component cardinality curves, LP bounds and the checked gap on a synthetic instance"></p>

Panel (a) shows a seeded synthetic instance; (b) and (c) are the curves and bounds that `dialdet.solver.allocate` exports in its certificate for that instance.

## 7 · Risk control and data roles

The deployed policy (fallback included) is calibrated over a finite family of 24 $(\rho,\lambda)$ configurations. For per-image waste $R_w=(|S|-C)/K$ and shortfall $R_a=(Q-C)/Q$, each mean is bounded by an empirical-Bernstein bound with a union over $J=48$ hypotheses:

$$
U=\bar R+\sqrt{2s^2h/n}+\frac{7h}{3(n-1)},\qquad h=\log(2J/\alpha).
$$

<p align="center"><img src="docs/figures/fig12_risk_control.png" width="100%" alt="Configuration family, anatomy of the reported bounds and the overhead against calibration size"></p>

With probability at least .95, the development-AP maximizer among the 17 feasible configurations, $(\rho,\lambda)=(.08,1.25)$, meets the targets (.05, .10) set in advance: waste and shortfall are bounded by .037 and .066, with audit means .023 and .046.

<p align="center"><img src="docs/figures/fig13_data_roles.png" width="100%" alt="Data roles on CrowdHuman"></p>

Every CrowdHuman number comes from audit images that neither the deployed detector, the fold detectors, the encoder nor any tuning step has seen; calibration images enter the risk bounds only. Endpoints, comparators, test families, targets and qualitative scenes were fixed in a dated plan before any audit measurement (Appendix G).

### Which images serve which purpose, in every setting

<p align="center"><img src="docs/figures/fig22_data_roles.png" width="100%" alt="Uses against populations in the three protocols, with the split of every dataset"></p>

The sixteen settings follow three protocols, and in each of them every use draws on exactly one population:

| Use | CrowdHuman focal | CrowdHuman 8k | Public checkpoints, fold $f$ |
|---|---|---|---|
| Detector training | deployed: 15,000 train; folds: 11,250 each | the 8,000 replicate images | trained public checkpoint |
| Encoder fitting | `fit`: 13,000 train, out-of-fold candidates | `fit`: the 8,000 | `fold_f/train` of the opposite half |
| Epoch selection, temperature, local-rule and decoder tuning | `dev`: 2,000 train, 500 per fold | `dev`: the focal 2,000 | `fold_f/dev` of the opposite half |
| $(\rho,\lambda)$ selection | development AP among configurations feasible on `calibration` | deployed constants | deployed constants |
| Risk bounds | `calibration`: 2,000 val | – | – |
| Final metrics | `audit`: 2,370 val | `audit`: the focal 2,370 | `fold_0/audit` ∪ `fold_1/audit`: the whole split |

The ten COCO settings share the halves of val2017 (2,500 audited per fold, 2,000 fit and 500 dev from the other half), the three public CrowdHuman checkpoints share the halves of CrowdHuman val, and CityPersons uses the halves of its 500 val images. [`configs/data_roles.json`](configs/data_roles.json) holds every rule, seed and count, and three commands make them concrete:

```bash
python run_dialdet_arrhenius.py make-roles --output roles --annotations coco_val2017=instances_val2017.json \
  crowdhuman_train=annotation_train.odgt crowdhuman_val=annotation_val.odgt citypersons_val=anno_val.mat
python run_dialdet_arrhenius.py apply-roles --roles roles/coco_val2017_crossfit/ROLES.json \
  --manifests frcnn_val2017/manifest.json --output manifests/coco_frcnn
python run_dialdet_arrhenius.py verify-roles --roles roles/coco_val2017_crossfit/ROLES.json --part fold_0 \
  --training run/fold_0/training --tuning run/fold_0/tuning/DECODER_TUNING.json --evaluation run/fold_0/evaluation --output check
```

`make-roles` writes one image-ID list per role with the SHA-256 of every list and annotation file, `apply-roles` builds the run manifests from the lists, and `verify-roles` confirms that a finished run fitted, selected, tuned and measured on exactly those images. [`data_roles/README.md`](data_roles/README.md) gives the per-setting table, the file formats and the Arrhenius job [`data_roles/dialdet_data_roles_arrhenius.sh`](data_roles/dialdet_data_roles_arrhenius.sh).

## 8 · Results reported in the paper

Sixteen settings span NMS-based, one-to-one and crowd-specific detectors on COCO, CrowdHuman and CityPersons. Every competing decoder, the local rule $L$ included, is tuned per setting on development data with 24 configurations, while DIAL-Det's constants stay fixed. Values are five-seed means with paired crossed image–seed bootstrap intervals and Holm correction within predeclared families.

<p align="center"><img src="docs/figures/fig14_results_settings.png" width="100%" alt="Gains in sixteen settings and gain against native allocation shortfall"></p>

DIAL-Det improves every setting; all sixteen gains survive Holm at $K=10$ and seven at $K=100$, and the five one-to-one COCO gains, pooled as predeclared, average .22 ± .12. The gain follows Eq. (1): matches recovered over $L$ grow linearly with the native shortfall (slope .15, 95% CI [.13, .16], $r=.97$), and the line fitted without the focal detector predicts its recovered rate, .85 against .87 observed.

<details>
<summary><b>Table 1</b> as numbers</summary>

| Dataset | Detector | $r_N$ (%) | Native | L | S | $\Delta_{100}$ | $\Delta_{10}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| COCO (AP) | YOLOv8n | 5.1 | 37.25 | 37.95 | 38.36 | .41 ± .25† | .80† |
| | YOLOv12-L | 4.3 | 53.61 | 54.12 | 54.52 | .40 ± .20† | .72† |
| | YOLO26s O2M | 4.6 | 48.42 | 48.88 | 49.21 | .33 ± .22† | .68† |
| | Faster R-CNN | 6.0 | 40.05 | 40.74 | 41.39 | .65 ± .29† | 1.20† |
| | Faster R-CNN, HP | 11.8 | 33.05 | 34.20 | 35.60 | 1.40 ± .60† | 2.05† |
| | D-FINE-L ◦ | 2.3 | 53.78 | 54.01 | 54.25 | .24 ± .26 | .60† |
| | DEIM-L ◦ | 2.4 | 54.49 | 54.72 | 55.02 | .30 ± .24 | .49† |
| | DEIMv2-S ◦ | 2.5 | 50.71 | 50.88 | 51.10 | .22 ± .31 | .57† |
| | DINO-R50 ◦ | 2.6 | 50.62 | 50.83 | 51.03 | .20 ± .27 | .53† |
| | YOLO26s O2O ◦ | 1.9 | 47.66 | 47.77 | 47.89 | .12 ± .29 | .42† |
| CrowdHuman (AP<sub>50</sub>) | **R50-FPN (focal)** | 5.6 | 86.90 | 88.25 | 89.20 | .95 ± .40† | 1.45† |
| | R50-FPN, 8k | 6.2 | 86.10 | 87.70 | 88.70 | 1.00 ± .42† | 1.55† |
| | DINO-R50 ◦ | 3.1 | 92.18 | 92.38 | 92.77 | .39 ± .33 | .78† |
| | CrowdDet | 3.6 | 90.55 | 90.69 | 91.11 | .42 ± .35 | .89† |
| | DDQ-DETR ◦ | 2.2 | 93.65 | 93.73 | 93.98 | .25 ± .32 | .44† |
| CityPersons (MR<sup>−2</sup> ↓) | R50-FPN | 5.4 | 12.90 | 11.62 | 10.88 | .74 ± .58 | 1.20† |

$r_N$: native shortfall $(Q-C)/Q$, pooled. $\Delta=S-L$ (CityPersons sign-flipped) with the 95% paired half-width at $K=100$. †: survives Holm. ◦: one-to-one detector.

</details>

<p align="center"><img src="docs/figures/fig15_results_decoders.png" width="100%" alt="Eleven decoders re-run on shared candidates"></p>

With frozen scores DIAL-Det exceeds all eleven re-run decoders on CrowdHuman and the ten that run on COCO ([Section 9](#9--decoders-compared) shows each decoder and how it runs). The closest, ASA-NMS on DIAL-Det's evidence and the appearance QUBO, trail by .50 ± .26 and .55 ± .27 AP<sub>50</sub>; since the shared evidence lifts ASA-NMS by only .15, the margin belongs to the rule. With their own scores, re-scoring methods gain .25–.45 and DIAL-Det .35 (reporting $q$), so it stays first.

<details>
<summary><b>Table 2</b> as numbers</summary>

| Evidence | Decoder | AP<sub>50</sub> | own scores | MR<sup>−2</sup> ↓ | JI | ms | COCO v8n | COCO FR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| native scores | Greedy NMS, tuned | 87.30 | – | 42.35 | 80.05 | .55 | 37.25 | 40.12 |
| | Soft-NMS | 88.20 | 88.45 | 41.85 | 80.45 | .90 | 37.69 | 40.63 |
| | DIoU-NMS | 88.10 | – | 41.90 | 80.38 | .75 | 37.64 | 40.38 |
| | CP-Cluster | 88.35 | 88.60 | 41.60 | 80.70 | 2.20 | 37.95 | 40.74 |
| method's own evidence | IoU-calibration | 88.30 | 88.75 | 41.75 | 80.60 | 1.25 | 37.81 | 40.59 |
| | Seq2Seq-NMS | 88.50 | – | 41.30 | 80.90 | 3.55 | – | – |
| | ASA-NMS | 88.55 | – | 41.25 | 80.85 | 2.55 | 37.96 | 40.81 |
| | Appearance QUBO | 88.65 | – | 41.15 | 81.00 | 3.80 | 38.10 | 40.94 |
| our $(q,r)$ | Local rule L | 88.25 | – | 41.30 | 80.70 | 2.25 | 37.95 | 40.74 |
| | ASA-NMS* | 88.70 | – | 41.10 | 81.05 | 2.60 | 38.02 | 40.98 |
| | DPP-MAP* | 88.60 | – | 41.35 | 80.95 | 3.35 | 38.04 | 40.90 |
| | **DIAL-Det S** | **89.20** | **89.55** | **40.20** | **81.80** | 3.65 | **38.36** | **41.39** |

CrowdHuman focal R50-FPN at $K=100$; ms covers evidence and selection. *: adaptation that uses $(q,r)$.

</details>

<p align="center"><img src="docs/figures/fig16_results_budgets.png" width="100%" alt="Budget sweep: source of recovered matches, gain against K, regime shares"></p>

At $K=100$ the report is full on 2% of images and 87% of the recovered matches are admissions into free slots; at $K=10$ it is full on 75% and 79% are replacements of a retained duplicate. The admission rule and the mass decide the loose regime, the exchange rule the tight one, and the gain rises from .95 to 1.45 AP<sub>50</sub> on CrowdHuman and from 1.40 to 2.05 AP on the COCO high-pressure subset.

<p align="center"><img src="docs/figures/fig17_results_mechanisms.png" width="100%" alt="Factorial contrasts, oracle evidence and identity diagnostics"></p>

The full objective adds .35 ± .26 over the matched quadratic and Algorithm 1 adds .25 ± .22 over greedy search; the mass loss adds .25 ± .18 under the full objective and .02 ± .16 under the quadratic, the pattern expected when mass learning pays only where the objective consumes the mass. With search error certified, the oracle sequence attributes what remains: oracle identity cuts the shortfall by .67k of 1.68k, oracle quality by .22k and both by 1.38k, and exact search then removes .04k. The residual is evidence error, mostly on existing support links (the identity oracle confined to the learned support still recovers .57k).

<p align="center"><img src="docs/figures/fig18_results_cost.png" width="100%" alt="Certificate status of audit images and decode-time breakdown"></p>

Algorithm 1 certifies 78.0% of audit images as rounded optima and 20.8% within the gate (fallback .04%). Decoding takes 3.65 ms per image on an A100 and one CPU core (p99 8.40 ms). The matching-audit miss bound of Theorem C1 is non-vacuous on 91.8% of images, at 2.9 misses per image against .71 realized.

## 9 · Decoders compared

<p align="center"><img src="docs/figures/fig20_decoder_catalogue.png" width="100%" alt="The thirteen methods: eleven comparison decoders, greedy G and DIAL-Det S"></p>

All eleven decoders of Table 2 run from this package on the same frozen candidates as DIAL-Det. The native-score decoders read the detector's boxes and scores; IoU-aware calibration and Seq2Seq-NMS are fitted on the encoder's training split; ASA-NMS uses spatial context and the appearance QUBO the frozen appearance features; the * adaptations and the local rule use DIAL-Det's $(q,r)$. Each decoder is tuned on development AP over its 24 configurations of Table E2, while DIAL-Det's constants stay fixed, and every method is evaluated on two tracks: membership with native scores restored, and its own output scores.

| Decoder | `--decoders` | Evidence | 24 development configurations |
|---|---|---|---|
| Greedy NMS | `nms` | native scores | IoU threshold (12) × score floor (2) |
| Soft-NMS | `soft_nms` | native scores, re-scored | Gaussian $\sigma$ (8) × score floor (3) |
| DIoU-NMS | `diou_nms` | native scores | IoU threshold (12) × distance exponent (2) |
| CP-Cluster | `cp_cluster` | native scores, re-scored | graph IoU $\theta$ (6) × weaker-friend IoU $\theta_n$ (4) |
| IoU-aware calibration | `iou_calibration` | fitted calibrator | decision threshold (24) |
| Seq2Seq-NMS | `seq2seq_nms` | fitted attention network | decision threshold (24) |
| ASA-NMS | `asa_nms` | spatial context | scale $\gamma$ (6) × threshold rate $\alpha$ (4) |
| Appearance QUBO | `appearance_qubo` | appearance features | unary (4) × overlap (3) × appearance (2) weights |
| Local rule L | `local` | $(q,r)$ | affinity threshold (24) |
| ASA-NMS* | `asa_nms_star` | $(q,r)$ | $\gamma$ (6) × $\alpha$ (4) |
| DPP-MAP* | `dpp_map_star` | $(q,r)$ | kernel scale $\zeta$ (8) × ridge (3) |

<p align="center"><img src="docs/figures/fig21_comparison_job.png" width="100%" alt="Comparison job on Arrhenius: six chained stages"></p>

[`comparison/dialdet_decoders_arrhenius.sh`](comparison/dialdet_decoders_arrhenius.sh) runs the whole comparison as one Slurm job: the frozen pool, the two cross-fit halves, then for every encoder seed and half the encoder, the two fitted decoders, the 11 × 24 development configurations and all thirteen methods at $K=100$ and $K=10$, followed by the union of both halves on both tracks, paired statistics of DIAL-Det against every method with Holm adjustment, and two archives.

```bash
sbatch comparison/dialdet_decoders_arrhenius.sh
DATASET=crowdhuman CROWDHUMAN_ROOT=/path/CrowdHuman CROWDHUMAN_EVALUATOR=/path/CrowdDetection \
  DETECTOR_WEIGHTS=/path/crowdhuman_fasterrcnn_r50_fpn.pt sbatch comparison/dialdet_decoders_arrhenius.sh
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_decoders_<jobid>.out
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_decoders_<jobid>.err
```

The table arrives in `outputs/dialdet_decoders_<dataset>/<RUN_NAME>/report/COMPARISON.md`, and `<tag>_minimal.zip` and `<tag>_full.zip` in the outputs folder. The same stages run one by one with `fit-decoders`, `tune-decoders`, `infer --decoders all`, `evaluate --track complete` and `decoder-report`; [comparison/README.md](comparison/README.md) gives every decision rule, grid, setting and output record.

## 10 · Qualitative examples

<p align="center"><img src="docs/figures/qualitative/how_to_read.png" width="100%" alt="Guide to the four decoders, the colours and which panels are identical"></p>

Seven COCO scenes in the layout of the paper's Fig. 2. Each strip decodes one frozen candidate pool four ways; boxes keep their native coordinates and scores, so the panels differ only in membership. In all seven scenes the reports of greedy G and DIAL-Det S are pixel-identical, and in five the local rule L produces the same report. Every panel differs from Native mainly in which candidate represents each object, because the learned quality $q$ ranks candidates differently from the native score. These are scenes where few objects compete for slots: the allocation term of Eq. (1) is small there, and Figure 14b predicts a small gain. Unmatched outputs that lie outside that term persist under every decoder.

**COCO 000000075612** (upper scene of the paper's Fig. 2; every decoder matches 9 objects)

<p align="center"><img src="docs/figures/qualitative/000000075612_annotated.jpg" width="100%" alt="COCO 000000075612, four decoders"></p>

① At the back of the group, Native and L report the person whose face the controller covers; G and S report the person behind the grey fleece. ② The monitor stays unmatched under every decoder.

**COCO 000000470779**

<p align="center"><img src="docs/figures/qualitative/000000470779_annotated.jpg" width="100%" alt="COCO 000000470779, four decoders"></p>

① G and S also report a wide box across the middle skiers that matches no object: a box straddling two people, the configuration analysed as bridging in [Section 5](#5--two-failures-beyond-the-bound). ② A second box on the skier in the green jacket and ③ boxes on the boots stay unmatched under every decoder (marked on Native).

**COCO 000000524850**

<p align="center"><img src="docs/figures/qualitative/000000524850_annotated.jpg" width="100%" alt="COCO 000000524850, four decoders"></p>

L, G and S coincide. They change the airplane's representative box relative to Native; the wide box over the wing and a small box near the bus stay unmatched in every panel.

**COCO 000000511599**

<p align="center"><img src="docs/figures/qualitative/000000511599_annotated.jpg" width="100%" alt="COCO 000000511599, four decoders"></p>

L, G and S coincide and change several representative boxes on the shore. The canopy boat, the truck on the far bank and one box in the middle group stay unmatched under every decoder.

**COCO 000000507797**

<p align="center"><img src="docs/figures/qualitative/000000507797_annotated.jpg" width="100%" alt="COCO 000000507797, four decoders"></p>

Every reported box is matched in all four panels. L, G and S coincide and differ from Native in representative boxes, the bus being the clearest.

**COCO 000000171190**

<p align="center"><img src="docs/figures/qualitative/000000171190_annotated.jpg" width="100%" alt="COCO 000000171190, four decoders"></p>

Every reported box is matched in all four panels; L, G and S coincide and choose different representatives than Native for the people at the table.

**COCO 000000085157**

<p align="center"><img src="docs/figures/qualitative/000000085157_annotated.jpg" width="100%" alt="COCO 000000085157, four decoders"></p>

Every reported box is matched in all four panels; L, G and S coincide and differ from Native in representative boxes.

The unmodified strips are in [`docs/figures/qualitative/source`](docs/figures/qualitative/source).

### Rendering compare4 panels on Arrhenius

<p align="center"><img src="docs/figures/fig19_qualitative_pipeline.png" width="100%" alt="Qualitative export job: select, export, infer, render, pack"></p>

[`qualitative/dialdet_compare4_arrhenius.sh`](qualitative/dialdet_compare4_arrhenius.sh) runs the whole export as one Slurm job: it selects 100 COCO val2017 images with at least eight annotated people (seed 2024), exports their frozen candidates, runs evidence inference and the four decoders at $K=100$ and $K=10$, and calls [`qualitative/dialdet_compare4.py`](qualitative/dialdet_compare4.py) to render the panels and a metric card per image (TP, DUP, FP, FN, mean IoU, $Q-C$).

```bash
EVIDENCE_CKPT=/path/to/evidence.pt sbatch qualitative/dialdet_compare4_arrhenius.sh
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_compare4_coco100_<jobid>.out
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_compare4_coco100_<jobid>.err
```

The job writes `<tag>_minimal.zip` and `<tag>_full.zip` to the outputs folder. [`qualitative/README.md`](qualitative/README.md) lists every setting, the output layout and the metric definitions; [`qualitative/dialdet_compare4_alvis.sh`](qualitative/dialdet_compare4_alvis.sh) is the same export in the Alvis job layout.

## 11 · Using the code

The [implementation map](docs/IMPLEMENTATION_STATUS.md) connects each component to its code and tests and states the supported experimental scope; the [method guide](docs/METHOD.md) gives the mathematical contract with the same figures.

### Detectors and datasets

<p align="center"><img src="docs/figures/fig23_detectors.png" width="100%" alt="Detector frameworks, the candidate contract, the per-image checks and the Arrhenius job"></p>

Every detector of the sixteen settings has an export preset in [`configs/detectors.json`](configs/detectors.json) and is read through its own framework: **torchvision** Faster R-CNN R50-FPN (`export-coco`, `export-crowdhuman`, `export-citypersons`), **Ultralytics** YOLOv8n, YOLOv12-L and both heads of YOLO26s, the **D-FINE, DEIM and DEIMv2** codebases, and **mmdetection 3.x** for DINO-R50, DDQ-DETR and CrowdDet (`export-candidates`). Each export freezes up to 500 candidate IDs, boxes, classes, native scores and features per image under the [candidate contract](IMPLEMENTATION_NOTES.md#2-frozen-candidate-contract), and checks on every image that the detector's own detections are among the exported candidates. `train-detector` trains the CrowdHuman R50-FPN detectors of the focal and 8k settings on the role lists, in the model `export-crowdhuman` builds, and `native-report` checks each export's native decoder against the Native and $r_N$ columns of Table 1, with the candidate counts of Table F3 for the focal detector. [detectors/README.md](detectors/README.md) gives the presets, the reading of each framework, the training values and the Arrhenius job [detectors/dialdet_detectors_arrhenius.sh](detectors/dialdet_detectors_arrhenius.sh).

| Dataset | Native annotation input | Quality used by the allocator | Evaluation |
|---|---|---|---|
| COCO | Instances JSON | Mean of ten probabilities at IoU 0.50–0.95 | Official `pycocotools` AP; global $K$ applied before the evaluator's per-category cap |
| CrowdHuman | Full-body ODGT, including ignore regions | Probability at IoU 0.50 | Native prediction ODGT; AP50/MR through a local upstream CrowdDetection evaluator checkout; AP50, MR⁻² and JI in process for the tables |
| CityPersons | Official MATLAB annotations | Probability at IoU 0.50 | Candidate export, training, allocation and matching audits; MR⁻² of the reasonable setup in process for the tables |

The CLI selects the dataset's quality target from the manifest and rejects conflicting explicit dataset options. The implemented comparison track changes membership and preserves native detector scores. See the [dataset workflows](docs/DATASETS.md) for export and evaluation commands, [detectors/README.md](detectors/README.md) for every detector, and the [implementation map](docs/IMPLEMENTATION_STATUS.md) for comparison tracks and controls.

### Tables of the paper and appendices

One Arrhenius job, [`tables/dialdet_tables_arrhenius.sh`](tables/dialdet_tables_arrhenius.sh), runs every encoder seed of the sixteen settings, the native decoders, the mechanism cells and removals, the eleven decoders of Table 2, the risk family, the latency run and the per-image diagnostics, then `make-tables` writes Tables 1–2, B2, D1, E2, E3 and F1–F6 as Markdown, CSV and LaTeX, and [`tools/dial_values.py`](tools/dial_values.py) checks the identities and orderings of Appendix H, writes `values.tex` and the plot data, and redraws the result figures from the measured values. Metrics and bootstrap replicates come from [`dialdet/evaluation_core.py`](dialdet/evaluation_core.py); the run layout, families and grids from [`configs/tables.json`](configs/tables.json). The [tables guide](tables/README.md) maps every table to its records.

```bash
sbatch tables/dialdet_tables_arrhenius.sh
python -m dialdet make-tables --runs <outputs>/dialdet_tables/tables/runs --output tables_out --workers 8
python tools/dial_values.py --values tables_out/tables.json --output ledger
```

### Auditing run outputs

[`tools/audit_run.py`](tools/audit_run.py) reads the outputs of any job and reports, check by check, what holds: every stage record re-hashes its artifacts and names the code that made it; every file a stage read was written by a stage that finished earlier; every hash has the structure of a SHA-256 digest; role lists re-hash, re-count and, given the annotation files, regenerate bit-for-bit; training folders, checkpoints and their populations agree; certificates replay through the independent checker; the value ledger holds every identity. [`validation/reference_runs/example_runs.zip`](validation/reference_runs/example_runs.zip) holds two reference runs made by the repository's own commands, a smoke run and the role lists of synthetic annotation files of the real sizes, which show what genuine records look like.

```bash
python tools/audit_run.py --root <outputs>/dialdet_tables/tables --report audit_report.json
python tools/audit_run.py --root <outputs>/dialdet_data_roles/roles --annotations coco_val2017=instances_val2017.json \
  crowdhuman_train=annotation_train.odgt crowdhuman_val=annotation_val.odgt citypersons_val=anno_val.mat
python tools/audit_run.py --root <outputs> --pack audit_bundle.zip
```

### Quick local verification

From this repository, use Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python run_dialdet_arrhenius.py self-test --output test_results
python run_dialdet_arrhenius.py smoke --output synthetic_check
```

For learned evidence, install a compatible PyTorch/torchvision build for your host, then run:

```bash
python -m pip install -r requirements_optional.txt
python run_dialdet_arrhenius.py self-test --neural --output neural_tests
python run_dialdet_arrhenius.py smoke --neural --device cpu --output neural_check
```

The neural smoke trains for two epochs, fits development temperature, performs held-out inference and replays allocation certificates on synthetic data. It is a functional check. [VALIDATION_REPORT.md](VALIDATION_REPORT.md) records the validation evidence and its scope.

The release checker also verifies package hashes, imports, CLI routing and shell syntax. Use an output directory outside the source tree:

```bash
python scripts/release_check.py --neural --output ../dialdet_release_check
```

#### Synthetic

[Two compact examples](validation/synthetic/README.md) check the allocation step of Algorithm 1. The script replays each certificate and independently scores every feasible subset under the rounded objective in Eq. (3).

```bash
python validation/synthetic/verify.py
```

One example fills both available slots. The other selects three candidates with a budget of ten, illustrating why the budget is an upper bound. See also the [synthetic job verification tools](tools/artifact_validation/README.md).

### Start a COCO study

Export a real frozen candidate pool using your images, annotations and compatible detector checkpoint:

```bash
python run_dialdet_arrhenius.py export-coco \
  --images /path/coco/val2017 \
  --annotations /path/coco/annotations/instances_val2017.json \
  --weights /path/fasterrcnn_resnet50_fpn.pt \
  --device cuda --output /path/coco_frozen
```

Copy and complete [configs/coco_study.example.json](configs/coco_study.example.json) with actual paths. The study command first prepares a reviewable execution plan:

```bash
python run_dialdet_arrhenius.py study \
  --specification configs/coco_study.example.json --output /path/coco_study
```

Run the planned study in an environment with the required compute allocation:

```bash
python run_dialdet_arrhenius.py study \
  --specification configs/coco_study.example.json --output /path/coco_study --execute
```

The default design uses five encoder seeds and two cross-fit folds. Each fold fits and tunes on the opposite half; each image appears once in the combined held-out predictions for a seed. **Compute AP on that union, then average dataset AP across seeds.** Paired image–seed statistics preserve this estimand. See the [COCO study guide](docs/COCO_STUDY.md) for configuration, execution, `--resume`, outputs and the precise supported statistical comparisons.

Public-checkpoint cross-fitting provides held-out encoder evaluation. It does not qualify for the paper's focal-detector population risk certificate. The separate complete-policy risk workflow is documented in the [experiment guide](docs/EXPERIMENTS.md#complete-policy-risk-workflow).

### Arrhenius deployment

The Arrhenius launchers use account `naiss2025-5-643-gpu`, partition `gpu`, storage root `/nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls`, and the GH200 environment. Install the repository at `<storage-root>/code/dialdet_reconstruction`, then preview and submit a smoke job:

```bash
DIAL_DRY_RUN=1 bash submit_dialdet_arrhenius.sh smoke
bash submit_dialdet_arrhenius.sh smoke
```

[README_ARRHENIUS.txt](README_ARRHENIUS.txt) gives the exact modules, environment path, data settings, submission options and per-stage commands. Normal jobs reuse the environment and install no dependencies. `full` denotes one 30-epoch pipeline for one fold and seed; the [study workflow](docs/COCO_STUDY.md) orchestrates the repeated COCO experiment. The compare4 qualitative job is described [above](#rendering-compare4-panels-on-arrhenius).

### Evidence a reader can inspect

Each completed CLI stage records inputs, source identity, arguments and output hashes in `RUN_MANIFEST.json`, with execution status in `RUN_STATUS.json`. Prediction artifacts bind selected candidates to their evidence and policy configuration; DIAL-Det outputs also record the certificate and its status. `verify-run` checks those recorded identities; `compare-results` connects a reported value to a numeric field in a verified, nonsynthetic run artifact. The [experiment guide](docs/EXPERIMENTS.md) documents their schemas and commands.

The recorded validation covers numerical behavior, training integration, synthetic experiments, package installation and launch interfaces. The validation report identifies the checks actually executed.

For a review, follow [REVIEWER_GUIDE.md](docs/REVIEWER_GUIDE.md). For development, use the [method-to-code-to-tests map](docs/IMPLEMENTATION_STATUS.md#method-to-code-to-tests), [focused ablation configurations](docs/ABLATIONS.md), [implementation notes](IMPLEMENTATION_NOTES.md), and [source provenance](SOURCE_PROVENANCE.json). Repository setup is described in [GITHUB_SETUP.md](docs/GITHUB_SETUP.md).

### Repository map

| Path | Contents |
|---|---|
| [`dialdet/`](dialdet) | candidate export, evidence network, objective, solver, certificate checker, comparison decoders, metrics, risk, statistics, study orchestration, CLI |
| [`comparison/`](comparison) | decoder comparison job for Arrhenius and its guide |
| [`data_roles/`](data_roles) | which images and annotations serve each use in every setting; role-list job for Arrhenius |
| [`detectors/`](detectors) | export presets of the sixteen detectors, CrowdHuman detector training, native checks; detector job for Arrhenius |
| [`qualitative/`](qualitative) | compare4 exporter and its Arrhenius and Alvis jobs |
| [`configs/`](configs) | paper defaults, ablation variants, study and Arrhenius templates |
| [`tables/`](tables) | job that produces every table and result figure from the runs, and its guide |
| [`tools/`](tools) | value ledger: identities, orderings, `values.tex`, plot data, result figures; audit of run outputs |
| [`tests/`](tests) | unit, integration and release tests |
| [`docs/`](docs) | method, experiments, datasets, ablations, reviewer guide, appendices PDF |
| [`docs/figures/`](docs/figures) | every figure of this page and the script that regenerates them |
| [`validation/`](validation) | recorded validation outputs and reference runs |

### Regenerating the figures

```bash
python docs/figures/make_figures.py
```

The script recomputes the analytic values quoted in the paper from `dialdet.objective`, checks every transcribed table for internal consistency and stops on a mismatch; [docs/figures/README.md](docs/figures/README.md) states how each figure is made.

## Citation

```bibtex
@misc{khalilisadaghiani2026dialdet,
  title  = {{DIAL-Det}: Learning Identity Mass for Budgeted Detection Allocation},
  author = {Khalili Sadaghiani, Abdolvahab and Nunez-Yanez, Jose},
  year   = {2026},
  note   = {Paper submitted to IEEE ICASSP. Code and technical appendices: https://github.com/VKHS/Dial-Det}
}
```

## License

© 2026 Abdolvahab Khalili Sadaghiani. The technical appendices, [`docs/Dial_Det_appendices.pdf`](docs/Dial_Det_appendices.pdf), are © 2026 Abdolvahab Khalili Sadaghiani and Jose Nunez-Yanez. All rights reserved. The [license](LICENSE) covers the code, configurations, data, run records, documentation, figures and appendices. The reviewers, area chairs, editors and program committee members who assess the paper may download the repository and run it for that assessment. Every other use, including copying, modification, redistribution and machine-learning training, requires written permission. The qualitative panels in [`docs/figures/qualitative/`](docs/figures/qualitative) are drawn on COCO val2017 images, which keep the licenses of their COCO images.

## Author

Repository author and maintainer: **Abdolvahab Khalili Sadaghiani**, Department of Electrical Engineering, Linköping University, Sweden ([ORCID 0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768)).
