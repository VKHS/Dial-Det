# Tables and result figures

Every table of the paper and its appendices, and every result figure, is computed from the per-image records of the runs. [`dialdet_tables_arrhenius.sh`](dialdet_tables_arrhenius.sh) chains all runs in one Arrhenius job; `make-tables` turns the records into the tables; [`tools/dial_values.py`](../tools/dial_values.py) checks the identities and orderings of Appendix H, writes the values for the LaTeX sources and redraws the result figures. [`configs/tables.json`](../configs/tables.json) fixes the seeds, budgets, test families, mechanism cells, retuning grids, risk targets and run layout.

## The job

```bash
DETECTORS_RUN=/path/outputs/dialdet_detectors/detectors \
ROLES_DIR=/path/outputs/dialdet_data_roles/roles/roles \
sbatch tables/dialdet_tables_arrhenius.sh
tail -f <logs>/dialdet_tables_<jobid>.out
tail -f <logs>/dialdet_tables_<jobid>.err
```

| Stage | Commands | Records written |
|---|---|---|
| `manifests` | `apply-roles` per cross-fitted export; focal and 8k manifests of the detector job | `manifests/<export>/` |
| `settings` | `pipeline` per export, seed and half: encoder training, local rule tuned on development (`--in-process`), inference at $K \in \{10, 25, 50, 100, 200\}$; `merge-crossfit`; `register-run` | `runs/<export>/seed<s>/registered/RUN.json` |
| `native` | `native-report` with the native decoder of every export | `runs/<export>/native/` |
| `mechanisms` | `pipeline --config configs/ablations/<variant>.json` for R, T, A and $\beta = 0$; `tune-solver` and `infer` for the quadratic objective, $\mu \equiv 1$ and $\rho = 0$ | `runs/mechanisms/<variant>/seed<s>/` |
| `comparison` | `fit-decoders`, `tune-decoders --in-process`, `infer --decoders all --precision fp16` on one pinned core | `runs/comparison/<export>/seed<s>/` |
| `risk` | `collect-risk`, `score-family`, and `risk-report` when `RISK_PROVENANCE` names the provenance file | `runs/risk/` |
| `timing` | `infer --precision fp16 --warmup 20` on one pinned core | `runs/timing/<export>/` |
| `diagnostics` | `diagnose`; the deployed seed adds `--exact --oracles --corruption`; the $\rho = 0$ run of the deployed seed is diagnosed for the price comparison | `diagnostics/diagnostics.jsonl` per run |
| `clone` | `clone-test` for unnormalized coverage, $\beta = 0$ and DIAL-Det | `runs/clone/<variant>/seed<s>/CLONE.json` |
| `dense` | `dense-groups` with every decoder under its tuned configuration | `runs/dense/seed<s>/DENSE_GROUPS.json` |
| `tables` | `make-tables` | `tables/TABLES.md`, `tables.json`, `csv/`, `latex/` |
| `ledger` | `tools/dial_values.py` | `ledger/LEDGER.md`, `values.tex`, `values.json`, `data/*.dat`, `figures/` |
| `pack` | two archives | `<tag>_minimal.zip`, `<tag>_full.zip` in the outputs folder |

`STAGES`, `SEEDS`, `EPOCHS`, `EXPORTS`, `CORRUPTION`, `TABLE_WORKERS` and `WARMUP` select parts of the run. A resubmitted job keeps every finished training, inference and diagnostic record and continues with the rest.

## Where each table comes from

| Table | Records | Computation |
|---|---|---|
| Table 1 | `settings`, `native` | `setting_result`: $r_N$, $r_L$, $r_S$ pooled over images; Native, $L$, $S$ as five-seed means; $\Delta_{100}$, $\Delta_{10}$ with the paired crossed image–seed bootstrap; Holm within the Allocation and Budget families; pooled one-to-one contrast |
| Table 2 | `comparison`, `timing` | `table2`: AP50 with native and with each method's own scores, MR⁻², JI, decode time, COCO AP on YOLOv8n and Faster R-CNN; External family |
| Table B2, E2, E3, D1 | configurations and code | `table_spec_rows`, `certificate_record_table`: constants of `configs/ablations/full.json`, the 24 configurations of every decoder grid, the test families, the fields of an exported certificate |
| Table F1 | `risk` | `risk_results`: empirical-Bernstein bound (9) with $J = 48$ for every configuration, the development-AP maximizer among the feasible pairs, the HP quintile, audit means |
| Table F2 | `diagnostics` of the deployed seed | `certificate_table`: status shares, gate ratio, exact optimum by (D.1) with its kind of proof (integer bounds or MILP tolerance), certified against true gap, miss bound (C.6) |
| Table F3 | `timing` | `workload_table`: candidates, support edges, retained edges, components, enumeration, splits, LPs, stage times, total and share above 8 ms |
| Table F4 | `diagnostics` of the full model and of −R, −T, −M | `identity_table`: pair recall, fragmentation, bridging, merges, splits, log-mass error, mass-robust exchanges |
| Table F5 | `diagnostics` of every seed, `settings` | `budget_table`: binding and full shares, admissions, replacements, refill rate; gains on CrowdHuman and COCO-HP |
| Table F6 | `settings` | per-seed $L$, $S$, $\Delta_{100}$, $\Delta_{10}$ of the focal setting with mean and SD |
| Sec. 3 and Figs. 3–5 | `native`, `mechanisms`, `diagnostics`, `clone`, `dense` | native miss counts of Eq. (1), factorial cells and Mechanism family, price comparison at $\rho = 0$, oracle sequence, corruption curves up to a share of .3, clone test, dense-group test for groups of two to eight, heterogeneity regression and the leave-focal-out prediction |

The definitions follow Table E1; [`dialdet/diagnostics.py`](../dialdet/diagnostics.py) computes the per-image quantities and [`dialdet/tables.py`](../dialdet/tables.py) pools them.

## Metrics and statistics

[`dialdet/evaluation_core.py`](../dialdet/evaluation_core.py) evaluates every image once: COCO matching per category at ten IoU thresholds with crowd regions, CrowdHuman matching with ignore regions for AP50 and MR⁻², the JI sweep over ten score thresholds with maximum-weight matching, and CityPersons MR⁻² of the reasonable setup. A bootstrap replicate reweights the matched detections by the multiplicity of each image in the resample, so 2,000 replicates cost 2,000 accumulations instead of 2,000 evaluator runs. The same functions score development data when `--in-process` is given to `pipeline`, `tune-local`, `tune-decoders` and `tune-solver`.

## Value ledger

```bash
python tools/dial_values.py --values tables/tables.json --output ledger
```

The ledger stops when an identity or an ordering fails: $|G| \ge H \ge Q \ge C \ge C_{ev}$ for the native decoder, $L$ and $S$; $\Delta = S - L$; the factorial's full cell against Table 1; the mass-loss removal against the mass-loss contrast; the oracle's first bar and the corruption origins against the focal $Q - C$; status shares summing to one; stage times summing to the total; bound (9) recomputed; the $K = 2$ boundary of Proposition 2(b) against enumeration and the closed form (C.3). It warns when a reported outcome changes: a risk bound above its target, the leave-focal-out prediction outside its 95% interval, or a statement of Sec. 3 or Appendix F. It then writes `values.tex` (`\dv{table1.coco_yolov8n.K100.delta}` and every other value), the data blocks of the plots and the six result figures through `docs/figures/make_figures.py --values`.

## Certificate replay

```bash
python tools/check_certificates.py <outputs>/dialdet_tables/tables --report certificates.json
```

The tool replays every certificate file of the job folder with `dialdet.certificate.check_certificate`, which needs no encoder and no LP solver, and counts the results per run and per status. [`tools/audit_run.py`](../tools/audit_run.py) replays 25 certificates per folder.

## Local check

```bash
python -m unittest tests.test_tables -v
```

The test builds a CrowdHuman-like and a COCO-like candidate pool, writes inference records in the format of `infer`, runs `diagnose`, `dense-groups`, `make-tables` and the ledger, and checks the metrics against hand-computed cases, the exact optimum against brute force and the bootstrap weights against duplicated images.
