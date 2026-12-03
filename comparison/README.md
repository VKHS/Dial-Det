# Decoder comparison

DIAL-Det is compared with the eleven decoders of Table 2 and with greedy search G, all on the same frozen candidate pool. Every method in this folder's job runs from the package itself: the decoders are in [`dialdet/decoders.py`](../dialdet/decoders.py), the two fitted ones in [`dialdet/learned_decoders.py`](../dialdet/learned_decoders.py), and fitting, tuning and the comparison table in [`dialdet/comparison.py`](../dialdet/comparison.py).

<p align="center"><img src="../docs/figures/fig20_decoder_catalogue.png" width="100%" alt="Catalogue of the thirteen methods"></p>

## The decoders

| Decoder | `--decoders` | Evidence | Decision rule | Development grid, 24 configurations |
|---|---|---|---|---|
| Greedy NMS | `nms` | native scores | keep a box unless a kept box of its class overlaps it above $t$ | $t\in\{.30,\ldots,.85\}$ × score floor $\{10^{-3},.05\}$ |
| Soft-NMS | `soft_nms` | native scores | Gaussian decay $s_j\leftarrow s_je^{-\mathrm{IoU}^2/\sigma}$ by every kept box; rank by decayed score | $\sigma\in\{.1,\ldots,.8\}$ × floor $\{10^{-3},.01,.05\}$ |
| DIoU-NMS | `diou_nms` | native scores | suppress when $\mathrm{IoU}-(\rho^2/c^2)^\beta\ge t$ | $t\in\{.30,\ldots,.85\}$ × $\beta\in\{.6,1\}$ |
| CP-Cluster | `cp_cluster` | native scores | two rounds of positive weaker-friend and negative stronger-neighbour confidence messages | $\theta\in\{.40,\ldots,.65\}$ × $\theta_n\in\{.75,.80,.85,.90\}$ |
| IoU-aware calibration | `iou_calibration` | fitted calibrator | dependent Beta calibration of the score and the Jaccard distance to the closest stronger box; keep $\hat p\ge t$ | $t\in\{0,.025,\ldots,.575\}$ |
| Seq2Seq-NMS | `seq2seq_nms` | fitted network | attention network re-scores each class's candidate sequence; keep $\hat p\ge t$ | $t\in\{0,.025,\ldots,.575\}$ |
| ASA-NMS | `asa_nms` | native scores and spatial context | suppress $j$ when $s_je^{-D_{mj}/(\gamma\,\mathrm{diag}_m)}\ge1-e^{-\alpha s_m}$ | $\gamma\in\{.05,\ldots,.175\}$ × $\alpha\in\{.05,.10,.15,.20\}$ |
| Appearance QUBO | `appearance_qubo` | appearance features | maximize unary scores minus appearance-gated overlap penalties | $w_u\in\{.3,.4,.5,.6\}$ × $w_o\in\{.2,.3,.4\}$ × $w_a\in\{.5,1\}$ |
| Local rule L | `local` | $(q,r)$ | keep in decreasing $q$ while $r$ to every kept box is below $t$ | $t\in\{.300,.325,\ldots,.875\}$ |
| ASA-NMS* | `asa_nms_star` | $(q,r)$ | the ASA rule with similarity $r^{0.1/\gamma}$ and unary $q$ | as ASA-NMS |
| DPP-MAP* | `dpp_map_star` | $(q,r)$ | greedy log-det MAP of $\zeta\,\mathrm{diag}(q)R_+\mathrm{diag}(q)$ under $\lvert S\rvert\le K$ | $\zeta\in\{10^{0.5},\ldots,10^{4}\}$ (8) × ridge $\{10^{-4},10^{-3},10^{-2}\}$ |
| Greedy G | `greedy` | $(q,r)$ | add the best positive marginal of $F$ | fixed constants |
| DIAL-Det S | `dialdet` | $(q,r)$ | Algorithm 1 on $F$ with the checked gap | fixed constants |

`--decoders decoders` selects the eleven comparison decoders and `--decoders all` adds `dialdet` and `greedy`. Untuned runs use the published defaults: NMS at .5, Soft-NMS $\sigma=.5$, DIoU-NMS $(.5,1)$, CP-Cluster $(\theta,\theta_n)=(.50,.80)$, ASA-NMS $(\gamma,\alpha)=(.10,.10)$, the QUBO weights $(.4,.3,1)$ and a calibrated or network threshold of 0 and .1.

### Reference choices

| Decoder | Realization |
|---|---|
| CP-Cluster | Graph edges join same-class boxes above $\theta$. Weaker friends above $\theta_n$ send $\frac{Q}{Q+1}(1-\hat P_i)\max\hat P$; the strongest eligible neighbour by $\alpha\hat P_j/\hat P_i+(1-\alpha)\mathrm{IoU}/\theta$ sends $\hat P_i\,\mathrm{IoU}$, with $\alpha$ = 1 then 0, $\theta$ raised by .2 after each of the two rounds and at most two suppressions per pair. Members are the top $K$ by propagated score. |
| ASA-NMS | $D_{mj}$ sums the top-left and bottom-right corner distances; the scale is $\gamma$ times the kept box's diagonal; scores stay unchanged and suppressed boxes leave. |
| ASA-NMS* | $r^{0.1/\gamma}$ replaces the spatial similarity and $q$ the unary; at the published $\gamma=.1$ the similarity is $r$ itself. |
| Appearance QUBO | Pair penalty $s_is_j(w_o\,\mathrm{IoU}+w_s\,\mathrm{IoM})\,((1-w_a)+w_a a_{ij})$ with $w_s=1-w_u-w_o$, IoM the intersection over the smaller box and $a_{ij}$ the clipped cosine similarity of the frozen appearance features. Components of up to 12 candidates are solved exactly, larger ones by steepest ascent with single flips and swaps; the cap $K$ follows score order. |
| IoU-aware calibration | Bivariate dependent Beta calibration in the Libby–Novick form of the native score and $1-\max\mathrm{IoU}$ to stronger boxes of the class: nine parameters, Brier loss, L-BFGS from four starts on at most two million candidates, labels from score-ordered matching at IoU .5 with ignore regions excluded. |
| Seq2Seq-NMS | Each class forms one sequence. Tokens carry nine geometry and score features and the normalized frozen appearance; two attention layers of width 64 with four heads, a learned IoU bias per head, a 128-unit feed-forward block and dropout .025; the target is one box per object by score-ordered matching at IoU .5; Adam at $10^{-4}$ for eight epochs. Written in NumPy with analytic gradients. |
| DPP-MAP* | One PSD projection per image; the greedy MAP adds the item with the largest Schur complement and stops when the determinant would not grow. |

## Running the comparison on Arrhenius

<p align="center"><img src="../docs/figures/fig21_comparison_job.png" width="100%" alt="Six chained stages of the comparison job"></p>

[`dialdet_decoders_arrhenius.sh`](dialdet_decoders_arrhenius.sh) is one Slurm job with six chained stages. From the code directory on Arrhenius:

```bash
sbatch comparison/dialdet_decoders_arrhenius.sh

DATASET=crowdhuman CROWDHUMAN_ROOT=/path/CrowdHuman CROWDHUMAN_EVALUATOR=/path/CrowdDetection \
  DETECTOR_WEIGHTS=/path/crowdhuman_fasterrcnn_r50_fpn.pt \
  sbatch comparison/dialdet_decoders_arrhenius.sh

tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_decoders_<jobid>.out
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_decoders_<jobid>.err
```

| Stage | Commands | Result |
|---|---|---|
| 1 frozen pool | `export-coco` or `export-crowdhuman`, or `POOL_MANIFEST`; `validate-manifest` | `frozen/manifest.json`, `validation/MANIFEST_CHECK.json` |
| 2 halves | `make-crossfit` | `folds/fold_0.json`, `folds/fold_1.json` |
| 3 seed × half | `pipeline --decoders all`: `train`, `fit-decoders`, `tune-decoders`, `infer`, `evaluate` | `seed_<s>/fold_<f>/` with `decoder_models/`, `tuning/DECODER_TUNING.json`, `inference/`, `evaluation/` |
| 4 union | `merge-crossfit`, `evaluate --track membership`, `evaluate --track complete` | `seed_<s>/union/`, `seed_<s>/evaluation_membership/`, `seed_<s>/evaluation_complete/` |
| 5 statistics | `paired-statistics` for DIAL-Det against each method, budget and metric; `decoder-report` | `statistics/`, `report/COMPARISON.md`, `report/COMPARISON.json` |
| 6 pack | two archives | `<tag>_minimal.zip`, `<tag>_full.zip` in the outputs folder |

| Variable | Default | Meaning |
|---|---|---|
| `DATASET` | `coco` | `coco`, `crowdhuman`, or `synthetic` for a quick check with `POOL_MANIFEST` |
| `POOL_MANIFEST` | export in stage 1 | an existing frozen pool with role `pool` |
| `DETECTOR_WEIGHTS` | `ckpt/fasterrcnn_resnet50_fpn_coco.pth` | detector checkpoint for the export |
| `COCO_ROOT`, `CROWDHUMAN_ROOT`, `IMAGES` | under the storage root | dataset locations |
| `EVAL_ANNOTATIONS`, `DEV_ANNOTATIONS` | val annotations | audit and development annotation files |
| `CROWDHUMAN_EVALUATOR` | `code/CrowdDetection` | upstream APMR toolkit for CrowdHuman AP50 and MR |
| `SOLVER_JSON` | `configs/paper_defaults.json` | DIAL-Det constants |
| `SEEDS` | `1 2 3 4 5` | encoder seeds |
| `SPLIT_SEED`, `DEV_FRACTION` | `20261022`, `0.2` | cross-fit split |
| `EPOCHS`, `DECODER_EPOCHS` | `30`, `8` | encoder and Seq2Seq-NMS epochs |
| `BUDGETS` | `100 10` | report budgets |
| `STATS_METRICS`, `STATS_REPEATS` | `mean_image_shortfall pooled_shortfall`, `2000` | paired matching statistics |
| `STATS_AP`, `STATS_AP_REPEATS` | `0`, `200` | `STATS_AP=1` adds the COCO AP bootstrap, which re-runs COCOeval per replicate |
| `RUN_NAME` | `split<SPLIT_SEED>` | run folder; resubmitting with the same name resumes after the last completed stage |

Outputs go to `<storage>/outputs/dialdet_decoders_<dataset>/<RUN_NAME>/`. The minimal archive holds the comparison table, every `EVALUATION.json`, `DECODER_TUNING.json`, `DECODER_MODELS.json`, `INFERENCE.json`, the paired statistics and the job logs; the full archive holds the whole run folder.

## Running the stages by hand

```bash
python run_dialdet_arrhenius.py fit-decoders --manifest fold_0.json --output models --seed 1
python run_dialdet_arrhenius.py tune-decoders --manifest fold_0.json --output tuning \
  --checkpoint evidence.pt --decoder-models models --device cuda \
  --coco-annotations instances_val2017.json
python run_dialdet_arrhenius.py infer --manifest fold_0.json --output inference \
  --checkpoint evidence.pt --decoders all --decoder-models models \
  --decoder-tuning tuning/DECODER_TUNING.json --budgets 100 10 --device cuda
python run_dialdet_arrhenius.py evaluate --manifest fold_0.json --predictions inference \
  --output evaluation_complete --track complete --coco-annotations instances_val2017.json
python run_dialdet_arrhenius.py decoder-report --output report \
  --evaluations seed_*/evaluation_membership/EVALUATION.json \
  --complete seed_*/evaluation_complete/EVALUATION.json \
  --statistics statistics/*/PAIRED_STATISTICS.json
```

| Record | Contents |
|---|---|
| `DECODER_MODELS.json` | fitted files with SHA-256, training image IDs, seed, calibration parameters and Brier loss, network configuration and loss per epoch |
| `DECODER_TUNING.json` | for every decoder its 24 configurations with development scores, the selected configuration, the metric and the hashes of manifest, checkpoint and models |
| prediction rows | `selected_indices`, native scores, `own_scores` for methods that output scores (DIAL-Det: $q$), `decode_seconds`, policy binding |
| `COMPARISON.json`, `COMPARISON.md` | per method and budget the seed-mean metrics of both tracks; paired contrasts with normal intervals, Holm-adjusted p within each budget-and-metric family |

[`tests/test_decoders.py`](../tests/test_decoders.py) checks every rule against hand-computed cases, the exact QUBO against enumeration, the fast DPP against the reference greedy MAP, both learned decoders' gradients against finite differences, and inference and evaluation of all thirteen methods on both tracks.
