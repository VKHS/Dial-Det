# Implementation status and evidence map

**The core DIAL-Det computation is implemented:** learned relational evidence, identity-mass training, at-most-$K$ allocation, independent certificate replay and held-out evaluation. The repository also provides executable COCO study orchestration and reproducible run records. The tables below state the supported computation, evaluation interfaces and experiment requirements.

Use [VALIDATION_REPORT.md](../VALIDATION_REPORT.md) for recorded execution results, [METHOD.md](METHOD.md) for the mathematical contract, and [IMPLEMENTATION_NOTES.md](../IMPLEMENTATION_NOTES.md) for the detailed design specification. Test availability below identifies coverage; it does not by itself establish that a test ran in a particular environment. Optional neural and external-evaluator dependencies are identified in the validation report.

## Method-to-code-to-tests

Paper references identify the main paper or supplement; exact source files are identified by [SOURCE_PROVENANCE.json](../SOURCE_PROVENANCE.json).

| Contract | Main implementation | Focused tests |
|---|---|---|
| Frozen candidate identity and annotation roles — Appendix B.1/B.6 | [`data.py`](../dialdet/data.py), [`exporter.py`](../dialdet/exporter.py), [`detection_datasets.py`](../dialdet/detection_datasets.py) | [`test_data_metrics.py`](../tests/test_data_metrics.py), [`test_detection_datasets.py`](../tests/test_detection_datasets.py), [`test_evidence.py`](../tests/test_evidence.py) |
| Two support branches, gated encoder, nested quality, symmetric identity — Appendix B.2–B.4 | [`evidence.py`](../dialdet/evidence.py) | [`test_evidence.py`](../tests/test_evidence.py) |
| Mass/transitivity losses, checkpoint resume, development temperature — Appendix B.5 | [`evidence.py`](../dialdet/evidence.py), [`training.py`](../dialdet/training.py) | [`test_evidence.py`](../tests/test_evidence.py), [`test_detection_workflow.py`](../tests/test_detection_workflow.py), [`test_pipeline_integrity.py`](../tests/test_pipeline_integrity.py) |
| Unthresholded mass, objective, analytic admission/exchange rules — paper Propositions 1–2 | [`objective.py`](../dialdet/objective.py) | [`test_solver.py`](../tests/test_solver.py) |
| Cardinality search, split correction, DP, LP witnesses and checked gaps — Algorithm D1 | [`solver.py`](../dialdet/solver.py), [`certificate.py`](../dialdet/certificate.py) | [`test_solver.py`](../tests/test_solver.py) |
| Maximum matching, risk weighting and retrospective miss bound — Appendix C.1/C.8, E.1 | [`metrics.py`](../dialdet/metrics.py), [`audit_bound.py`](../dialdet/audit_bound.py) | [`test_data_metrics.py`](../tests/test_data_metrics.py), [`test_audit_bound.py`](../tests/test_audit_bound.py) |
| Official COCO evaluation, CrowdHuman adapter, fixed high-pressure subset — Appendix E | [`metrics.py`](../dialdet/metrics.py), [`crowdhuman.py`](../dialdet/crowdhuman.py), [`cli.py`](../dialdet/cli.py) | [`test_integration.py`](../tests/test_integration.py), [`test_crowdhuman.py`](../tests/test_crowdhuman.py), [`test_evaluation.py`](../tests/test_evaluation.py), [`test_detection_workflow.py`](../tests/test_detection_workflow.py) |
| Cross-fit roles and held-out union — Appendix B.6 | [`data.py`](../dialdet/data.py), [`crossfit.py`](../dialdet/crossfit.py) | [`test_data_metrics.py`](../tests/test_data_metrics.py), [`test_integration.py`](../tests/test_integration.py) |
| Complete 24-policy family and simultaneous bounds — Appendix C.9/E.10 | [`risk_runtime.py`](../dialdet/risk_runtime.py), [`development.py`](../dialdet/development.py), [`risk.py`](../dialdet/risk.py) | [`test_risk_provenance.py`](../tests/test_risk_provenance.py), [`test_integration.py`](../tests/test_integration.py), [`test_data_metrics.py`](../tests/test_data_metrics.py) |
| Paired image–seed bootstrap and full-dataset AP recomputation — Appendix E.9 | [`statistical_workflow.py`](../dialdet/statistical_workflow.py), [`statistics.py`](../dialdet/statistics.py) | [`test_statistics_workflow.py`](../tests/test_statistics_workflow.py) |
| Numerical, semantic, population and policy identities; verified results | [`provenance.py`](../dialdet/provenance.py), [`artifacts.py`](../dialdet/artifacts.py), [`results.py`](../dialdet/results.py) | [`test_provenance.py`](../tests/test_provenance.py), [`test_artifacts_results.py`](../tests/test_artifacts_results.py), [`test_pipeline_integrity.py`](../tests/test_pipeline_integrity.py) |
| COCO study planning/execution/resume and paired analysis | [`study.py`](../dialdet/study.py) | [`test_study.py`](../tests/test_study.py) |
| Package integrity, CLI execution and Arrhenius routing | [`release_check.py`](../scripts/release_check.py), root shell launchers | [`test_release.py`](../tests/test_release.py) |
| Comparison decoders of Table 2 and their Table E2 development grids — Appendix E.4 | [`decoders.py`](../dialdet/decoders.py) | [`test_decoders.py`](../tests/test_decoders.py) |
| IoU-aware calibration and Seq2Seq-NMS, fitted on the encoder's training split — Appendix E.4 | [`learned_decoders.py`](../dialdet/learned_decoders.py) | [`test_decoders.py`](../tests/test_decoders.py) |
| Fitting, development tuning, both output tracks and the Holm-adjusted comparison table | [`comparison.py`](../dialdet/comparison.py), [`cli.py`](../dialdet/cli.py) | [`test_decoders.py`](../tests/test_decoders.py) |
| Decoder comparison on Arrhenius: six chained stages, two archives | [`dialdet_decoders_arrhenius.sh`](../comparison/dialdet_decoders_arrhenius.sh) | executed end to end on synthetic data |
| Data roles of every setting: specification, image-ID lists from the official annotations, manifests from the lists, run checks — Appendix B.6, Table B1 | [`data_roles.py`](../dialdet/data_roles.py), [`data_roles.json`](../configs/data_roles.json) | [`test_data_roles.py`](../tests/test_data_roles.py) |
| Role-list job on Arrhenius | [`dialdet_data_roles_arrhenius.sh`](../data_roles/dialdet_data_roles_arrhenius.sh) | executed end to end on synthetic annotation files of the real sizes |
| Candidate contract of every detector: selection, features, per-image checks — Appendix B.1, Table B2, E.5 | [`candidate_export.py`](../dialdet/candidate_export.py), [`detector_adapters.py`](../dialdet/detector_adapters.py), [`detectors.json`](../configs/detectors.json) | [`test_candidate_export.py`](../tests/test_candidate_export.py) |
| Native decoders of the detectors; checks against the Native and $r_N$ columns of Table 1 and the candidate counts of Table F3 | [`native.py`](../dialdet/native.py) | [`test_candidate_export.py`](../tests/test_candidate_export.py) |
| CrowdHuman R50-FPN detectors: deployed, four folds, 8k — Appendix B.6, Table B1 | [`detector_training.py`](../dialdet/detector_training.py), [`detector_training.json`](../configs/detector_training.json) | [`test_detector_training.py`](../tests/test_detector_training.py) |
| Detector job on Arrhenius | [`dialdet_detectors_arrhenius.sh`](../detectors/dialdet_detectors_arrhenius.sh) | executed end to end with stand-in training and export on synthetic CrowdHuman files |
| In-process metrics: COCO AP and AP50, CrowdHuman AP50, MR⁻² and JI, CityPersons MR⁻² of the reasonable setup; image-weighted replicates — Appendix E.9, Table 2 | [`evaluation_core.py`](../dialdet/evaluation_core.py) | [`test_tables.py`](../tests/test_tables.py): hand-computed cases, crowd regions, weights against duplicated images |
| Per-image diagnostics of Table E1: workload, certificates, exact optimum (D.1), miss bound, identity evidence, mass-robust exchanges, budget decomposition, oracle sequence, corruption, dense groups, clone test — Appendix E.6–E.7, Tables F2–F5 | [`diagnostics.py`](../dialdet/diagnostics.py) | [`test_tables.py`](../tests/test_tables.py): (D.1) against brute force, decomposition, cliques, clones, corruption |
| Solver retuning for the mechanism cells and run registration | [`mechanisms.py`](../dialdet/mechanisms.py) | [`test_tables.py`](../tests/test_tables.py) |
| Tables 1–2, B2, D1, E2, E3, F1–F6, mechanism family, heterogeneity regression — Appendices E.8–E.10, F | [`tables.py`](../dialdet/tables.py), [`tables.json`](../configs/tables.json) | [`test_tables.py`](../tests/test_tables.py): a two-dataset study through `make-tables` |
| Value ledger of Appendix H: identities, orderings, warnings, `values.tex`, plot data, result figures | [`dial_values.py`](../tools/dial_values.py), [`make_figures.py`](figures/make_figures.py) `--values` | [`test_tables.py`](../tests/test_tables.py) |
| Tables job on Arrhenius | [`dialdet_tables_arrhenius.sh`](../tables/dialdet_tables_arrhenius.sh) | executed end to end with stand-in training and inference on synthetic CrowdHuman and COCO files |
| Audit of run outputs: stage records, stage order from the files each stage read, digest structure, role lists, training folders and checkpoints, certificate replay, value ledger | [`audit_run.py`](../tools/audit_run.py) | [`test_audit_run.py`](../tests/test_audit_run.py): reference runs pass, a changed result fails, digest rule on random digests, stage order |
| Reference runs of the repository's own commands: smoke run and role lists of synthetic annotation files of the real sizes | [`example_runs.zip`](../validation/reference_runs/example_runs.zip) | [`test_audit_run.py`](../tests/test_audit_run.py) |
| Compare4 qualitative export: selection, four-decoder panels, metric cards, archives | [`dialdet_compare4.py`](../qualitative/dialdet_compare4.py), [`dialdet_compare4_arrhenius.sh`](../qualitative/dialdet_compare4_arrhenius.sh) | [`test_qualitative.py`](../tests/test_qualitative.py) |
| Figures of the README and this guide, with checks of every quoted analytic value | [`make_figures.py`](figures/make_figures.py) | runs its own checks before drawing |

The tests include exhaustive small-instance objective comparisons, LP-bound checks, split correction, negative cardinality values, empty reports, nonfinite-evidence fallback, certificate tampering, annotation semantics, disjoint data roles, and bootstrap image multiplicity. These targeted checks make the method inspectable beyond a successful import.

## Integration boundaries

| Area | Implemented and available | Boundary a reader should retain |
|---|---|---|
| Detector export | Every detector of the sixteen settings through a preset of `configs/detectors.json`: torchvision Faster R-CNN R50-FPN (`export-coco`, `export-crowdhuman`, `export-citypersons`); Ultralytics YOLO heads, the D-FINE, DEIM and DEIMv2 codebases and mmdetection 3.x DETR, RoI and multi-instance heads (`export-candidates`); CrowdHuman R50-FPN training on the role lists (`train-detector`) | Each export runs the detector's own framework and checkpoint, given with `--checkpoint`, `--config` and `--codebase`; every image is checked against the detector's own detections, and `native-report` sets the native decoder next to Table 1 |
| Dataset input | COCO instances JSON, CrowdHuman full-body ODGT, CityPersons MAT | Correct images, annotations and compatible checkpoints must be supplied |
| Benchmark evaluation | Official COCO AP; CrowdHuman AP50/MR through a local upstream evaluator checkout | CityPersons official MR and CrowdHuman JI are external; matching counts never substitute for these metrics |
| Output tracks | Membership track with native scores restored (`evaluate --track membership`) and own-score track with each method's output scores, DIAL-Det reporting $q$ (`evaluate --track complete`) | The own-score track carries no frozen-score certificate |
| Comparison decoders | Greedy NMS, Soft-NMS, DIoU-NMS, CP-Cluster, IoU-aware calibration, Seq2Seq-NMS, ASA-NMS, appearance QUBO, local rule L, ASA-NMS* and DPP-MAP*, with greedy G on the full objective; `infer --decoders all` runs all thirteen methods | Each decoder is tuned on development AP over its 24 configurations of Table E2 (`tune-decoders`); IoU-aware calibration and Seq2Seq-NMS are fitted on the encoder's training split (`fit-decoders`) |
| DPP-MAP* | Kernel $\zeta\,\mathrm{diag}(q+\epsilon)R_+\mathrm{diag}(q+\epsilon)$ with PSD projection, ridge and unit diagonal; greedy log-determinant MAP under $\lvert S\rvert\le K$ by incremental Cholesky | $\zeta$ over eight log-spaced values and ridge over $\{10^{-4},10^{-3},10^{-2}\}$, chosen on development data |
| Study automation | COCO two-fold/five-seed plan, execution and resume; union evaluation; paired statistics; a study may list the decoders it compares | Real study outputs stay with their runs; the package carries the code and its validation |
| Ablations | Fresh-training variants in the [ablation guide](ABLATIONS.md); factorial cells, removals N and P, oracle sequence, corruption, dense-group and clone tests in [`diagnostics.py`](../dialdet/diagnostics.py) and [`configs/tables.json`](../configs/tables.json) | The tables job runs every cell and test ([tables guide](../tables/README.md)) |
| Risk | All policies, fallback-inclusive losses, development scoring and finite-family bounds | A population guarantee depends on external independence, detector history and prior fixing of the policy family; public-checkpoint cross-fitting remains ineligible |
| Statistical comparisons | Paired diagnostics and official COCO AP/AP50/AP75; normal primary and diagnostic percentile intervals; Holm adjustment within each budget-and-metric family in `decoder-report` | CrowdHuman and CityPersons paired statistics use the matching diagnostics |
| Runtime | Evidence and decode time of every method in every prediction row (`evidence_seconds`, `decode_seconds`), solver timings in each certificate | Times depend on the host; the paper reports A100 measurements |

## Explicit reference choices

The following choices specify the reference implementation, including the network internals, training procedure, split construction and certificate arithmetic.

| Decision | Reference realization |
|---|---|
| Frozen appearance | Spatial mean of the detector's RoIAlign features for two-stage and YOLO models; the final decoder query for DETR-type models |
| YOLO exports | Ultralytics validation preprocessing (long side 640, centred in $\lceil s\cdot 640/32+0.5\rceil\cdot 32$ pixels per side, value 114); score floor .001 with one candidate per anchor and class; NMS at IoU .7 with 300 detections as native decoder; the one-to-one head keeps its top 300 anchors by best class score, then its top 300 pairs; RoIAlign means (7 × 7, sampling ratio 2) on the anchor's pyramid level, placed in that level's channel block |
| DETR-type exports | The postprocessor's or head's own top query–class pairs of the final decoder layer, no score floor; the feature is the input of the classification layer whose output equals the final logits |
| mmdetection RoI heads | Score floor, NMS IoU and detection count from `rcnn` of the configuration's test settings; features are spatial means of the RoI extractor output |
| CrowdHuman detector training | The model `export-crowdhuman` builds (torchvision's default anchors, input 800/1333, default RPN and RoI heads), trained from ImageNet ResNet-50 with frozen batch normalization; SGD, momentum .9, weight decay $10^{-4}$, .02 per 16 images, 800 warm-up iterations, 30 epochs with steps at 24 and 27, batch 8, flip .5, mixed precision; anchors and proposals covering an ignore region beyond .5 of their area are neither positive nor negative |
| Rescue compatibility | Same-class filtering also applies to appearance-rescue neighbors |
| Network internals | Hidden width 160, specified symmetric geometry, LeakyReLU attention and GELU/LayerNorm residual transformations |
| Pair supervision | Every eligible support pair is used, so importance weights are one |
| Optimizer details | One image per step, gradient clipping at 5, no learning-rate schedule, development temperature in $[0.05,20]$ |
| Internal development split | The opposite cross-fit half is split 80/20 for fitting/development; split seed and IDs are recorded |
| Component splitting | Deterministic strongest-edge-first, size-limited Kruskal merging with a checked correction for removed interactions |
| Certificate arithmetic | Exact dyadic/rational witness checking and integer dynamic programs; a conservative realization distinct from the paper's floating directed-rounding implementation |
| Cut workload | At most 2,048 enumerated maximal cliques by default; omitted cuts loosen the bound |
| Local fallback | Threshold 0.5 until a development-tuned value is supplied; annotation-enabled pipelines tune it before audit inference |
| Data-role streams | Seed 20261022 with NumPy streams (seed, 0) for the four detector folds, (seed, 1, k) for 500 development images per fold, (seed, 2) for the 2,000/2,370 val split and (seed, 3) for the 8,000 replicate images; cross-fitted settings take 20% of the fitting half as development |
| Comparison grids | Table E2's 24 configurations per decoder; for the two-parameter decoders the published defaults sit at the centre of a 6 × 4 grid: CP-Cluster $(\theta,\theta_n)=(.50,.80)$, ASA-NMS $(\gamma,\alpha)=(.10,.10)$ |
| CP-Cluster | Two message rounds, $\alpha$ = 1 then 0, overlap threshold raised by .2 after each round, suppression count capped at 2, ranking by the propagated scores |
| ASA-NMS and ASA-NMS* | Summed top-left and bottom-right corner distances scaled by $\gamma$ times the kept box's diagonal; threshold $1-e^{-\alpha s_m}$; the * adaptation uses $r^{0.1/\gamma}$ as similarity and $q$ as unary, equal to $r$ at the published $\gamma$ |
| Appearance QUBO | Pair penalty $s_is_j(w_o\mathrm{IoU}+w_s\mathrm{IoM})((1-w_a)+w_a a_{ij})$ with $w_s=1-w_u-w_o$ and $a_{ij}$ the clipped cosine similarity of the frozen appearance features; exact enumeration for components up to 12 candidates, steepest ascent with swaps above; the cap is applied in score order |
| IoU-aware calibration | Bivariate dependent Beta calibration (Libby–Novick form) of the native score and the Jaccard distance to the closest stronger box of the class; nine parameters fitted by the Brier loss with L-BFGS from four starts on at most two million training candidates |
| Seq2Seq-NMS | Per-class candidate sequences; nine geometry and score features plus the normalized frozen appearance; two attention layers of width 64 with four heads, a learned IoU bias per head and a 128-unit feed-forward block; dropout .025; one-to-one targets by score-ordered matching at IoU .5; Adam at $10^{-4}$ for eight epochs |
| Mechanism retuning | The quadratic objective ($\eta = 0$) retunes $(\rho, \lambda)$ over the 24 pairs of Table B2; $\mu \equiv 1$ retunes $\eta \in \{.05, .1, .15, .2, .3, .4, .6, .8\}$; $\rho = 0$ keeps the other deployed weights; every choice maximizes development AP50 of the in-process evaluator at $K = 100$ |
| Mass-robust exchanges | Single exchanges of a reported candidate for an unreported one inside the same component of the $\tilde r$-graph; reference masses count same-identity support neighbours on the mass-supervised units |
| Corruption | Shares 0, .05, .1 and .2 of the same-object support links; removal sets $r = 0$, bridging sets $r = 1$ between eligible candidates of distinct objects with IoU ≥ .1; one random stream per image, share and kind |
| Dense groups and clones | Dense groups decode the evidence restricted to the candidates eligible for the group, masses recomputed on that pool; the clone test copies the highest-scoring eligible candidate of one object, on audit images whose pool stays within 500 candidates |
| Bootstrap weights | A replicate weights each matched detection by the multiplicity of its image; the trapezoid AP of CrowdHuman expands integer weights into repeated points, which reproduces the evaluation of duplicated images |

Detector checkpoints, frozen candidate exports and benchmark experiment artifacts are external inputs. Each experiment records its own fitting populations, split seed, evidence checkpoint and evaluator settings.

## What makes a result ready to report

A completed real-data experiment should supply its source revision, frozen export identity, data roles, checkpoints, development-selected settings, all held-out predictions and evaluator identity. The five-seed study should additionally retain each seed's complete fold union, dataset metrics and paired-statistics specification/output. Allocation status shares must include uncertified and fallback reports; empty reports must remain in the evaluation population.

`RUN_MANIFEST.json` and the associated hashes connect artifacts to the recorded inputs and implementation. They detect inconsistencies and changes; they are not an external signature, a preregistration or a proof of detector-training independence. The [reviewer guide](REVIEWER_GUIDE.md) gives a practical inspection sequence and the [experiment guide](EXPERIMENTS.md) defines the evidence schemas.

The paper reports the measured results of the sixteen settings, the eleven decoder comparisons, the ablations, the statistical tests and the decoding times. [VALIDATION_REPORT.md](../VALIDATION_REPORT.md) records the checks run on this implementation itself.
