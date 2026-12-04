# Figures

Every figure in this folder is produced by [`make_figures.py`](make_figures.py) from the repository root:

```bash
python docs/figures/make_figures.py            # all figures
python docs/figures/make_figures.py fig07 fig08  # a subset
python docs/figures/make_figures.py --values tables_out/tables.json --output measured  # result figures from a run
```

With `--values`, the result figures (fig12 and fig14–fig18) are drawn from the `tables.json` that `make-tables` writes, and their annotations state the measured counts, intervals and regression values; the [tables guide](../../tables/README.md) describes the run that produces it.

The script needs NumPy, SciPy, Matplotlib and Pillow, and imports the `dialdet` package. Before drawing, it recomputes every analytic value quoted in the paper from `dialdet.objective` (the cut-offs .86 and .40, the exchange boundaries .84, .56 and .36, Examples C1 and C2), checks the closed-form exchange boundary against the executed objective on a grid, checks that each transcribed table is internally consistent (for example $S-L=\Delta_{100}$ in every row of Table 1 and Eq. (9) reproducing every bound of Table F1), and stops on any mismatch.

| Figure | Content | How it is made |
|---|---|---|
| [fig01](fig01_overview.png) | DIAL-Det at a glance | diagram |
| [fig02](fig02_budget_regimes.png) | Eq. (1) and the two budget regimes | diagram (segment widths schematic) |
| [fig03](fig03_identity_mass.png) | identity mass: coverage, duplicate blindness, clone test | schematic; Prop. 1b bands at the reported log-mass errors; clone test from App. E.6 |
| [fig04](fig04_evidence_encoder.png) | evidence encoder | diagram of `dialdet/evidence.py` |
| [fig05](fig05_support_graph.png) | overlap and rescue support | IoU and centre gate computed on the drawn boxes |
| [fig06](fig06_objective.png) | objective terms; marginal gain of four candidates | Eq. (6) evaluated, checked against `isolated_pair_marginal` |
| [fig07](fig07_admission_rule.png) | admission rule, five branches, nine kept-box settings | `admission_cutoff`, exact |
| [fig08](fig08_exchange_rule.png) | exchange rule at $K=2$ | `exchange_boundary` and the executed objective, exact |
| [fig09](fig09_evidence_failures.png) | fragmentation and bridging | `dialdet.objective.objective` on Examples C1 and C2 |
| [fig10](fig10_checked_allocation.png) | Algorithm 1 | diagram; status shares from Table F2 |
| [fig11](fig11_cardinality_curves.png) | cardinality curves, max-plus combination, checked gap | `dialdet.solver.allocate` on a seeded synthetic instance |
| [fig12](fig12_risk_control.png) | finite-family risk control | Eq. (9) on the calibration statistics of Table F1 |
| [fig13](fig13_data_roles.png) | data roles | diagram of Table B1 |
| [fig14](fig14_results_settings.png) | sixteen settings | Table 1 |
| [fig15](fig15_results_decoders.png) | eleven re-run decoders | Table 2 |
| [fig16](fig16_results_budgets.png) | budget sweep | Table F5 |
| [fig17](fig17_results_mechanisms.png) | factorial, oracle evidence, identity diagnostics | Sec. 3 and Table F4 |
| [fig18](fig18_results_cost.png) | certificate status and decode time | Tables F2 and F3 |
| [fig19](fig19_qualitative_pipeline.png) | compare4 qualitative job | diagram of `qualitative/` |
| [fig20](fig20_decoder_catalogue.png) | the thirteen methods with their rules and development grids | diagram of `dialdet/decoders.py` and Table E2 |
| [fig21](fig21_comparison_job.png) | decoder comparison job | diagram of `comparison/` |
| [fig22](fig22_data_roles.png) | which images serve which purpose in every setting | counts and rules of `configs/data_roles.json`, B.6 and Table B1 |
| [fig23](fig23_detectors.png) | detectors of the sixteen settings and their frozen candidate pools | presets of `configs/detectors.json`, B.1 and E.5 |
| [qualitative/](qualitative/) | seven annotated compare4 scenes and a reading guide | headers, brackets and callouts drawn over the strips in `qualitative/source/`, which are kept unmodified; identical panels are detected by exact pixel comparison |

Colours follow one order throughout: teal for DIAL-Det, then amber, violet and red, with greys for baselines and context. In the qualitative strips, green and red keep their matched and unmatched meaning.
