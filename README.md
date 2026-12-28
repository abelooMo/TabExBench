# TabExBench

How much does a tabular model gain from seeing a feature beyond its training range?
Version 0.20 retains the original 583 regression and 188 classification tasks and adds a separate small-table study with 313 regression and 107 classification configurations.
Save [the leaderboard](index.html) and [the evaluation guide](guide.html) in the same folder. Open index.html locally and use the page tabs to switch between them.
The offline page contains one sortable table. Select a suite and track,
then optionally display 95% percentile intervals. Each metric averages tasks
within tables and then weights eligible tables equally across models. For
each column the same dataset indices are resampled for all models (10,000
draws, seed 42). The degradation column averages raw OOD/IID RMSE ratios.
The supplementary metrics CSV also reports the median of table means.
Arrows indicate the preferred metric direction. The default order is OOD NRMSE.

## Paired small-table study in v0.20

Choose a task in the last group of the task menu. The study covers Ridge
(Logistic for classification), Forest, Kumo Tabular Small, TabPFN-3 and
TabPFN-3 OOD. The 420 configurations reuse observations. Compare models
within a panel and resample whole datasets. The original Core filters and
the original Elo pools remain separate.

* Progressive boundaries use the first registered axis in both directions.
  Keep the outer 10% tail fixed, enforce five distinct training boundaries
  from the median to the 90th percentile and keep training size fixed.
  Matched uses the intersection of eligible queries across all five levels.
* Conditional tasks hold out one tail of a linear residual while keeping both
  axes inside their marginal ranges. This is a proxy for conditional shift.
* Radial tasks hold out the outer region in standardized two-axis space.
  Hidden and explicit radius use identical splits. Only the explicit variant
  supplies the radius as an additional input. Residual and radius parameters
  are fitted on a disjoint reference quarter of each table.

See [the protocol](guide.html#frontiers), [eligibility](front_coverage.csv),
[zero-based splits](front_splits.csv), [scores](front_scores.csv),
[summary](front_summary.csv) and [paired changes](front_pairs.csv) with [100 jointly Holm-adjusted comparisons](front_comparisons.csv).
The paired file averages three seeds and then directions per table. Negative
changes favor the alternative. Regression uses the starting configuration's
training target standard deviation for both losses, whereas the leaderboard
normalizes each configuration separately. Classification uses log loss.

To rebuild the pages from published scores, run `python metrics.py`.
For a full rerun use the data, Kumo Small and TabPFN-3 setup below with the
v3 environment active, then run from the repository root

```sh
python frontiers.py manifest
for kind in linear forest kumo v3 v3ood; do
  python frontiers.py "$kind"
done
python front_publish.py
python metrics.py
python -m unittest
```

## Foundation models and paired extrapolation comparison in v0.19

All five additions cover the 435 eligible regression tasks and all 188
classification tasks. The 600-row cap, feature splits, boundary queries,
matched masks and training sizes are unchanged. No remote prediction API
is used. Pretraining overlap is unknown. The estimator budget varies by
model, so these are configuration comparisons, not compute-matched trials.

* [TabPFN-3](https://huggingface.co/Prior-Labs/tabpfn_3) and **TabPFN-3 OOD**
  use the default and 20260506_ood checkpoints. [The release notes](https://huggingface.co/Prior-Labs/tabpfn_3/discussions/2)
  describe the change. [Our audit](check_v3.py) compares every parameter
  tensor and checks which preprocessors actually execute at all three seeds.
  Both defaults use squashing_scaler_default and quantile_uni. The OOD
  classifier uses squashing_scaler_max10 and none. The OOD regressor uses
  quantile_uni_extrapolate and squashing_scaler_max10. Both arms use two
  estimators for classification and four for regression so both paths run.
* [LimiX-2M](https://huggingface.co/stable-ai/LimiX-2M) uses the frozen 2M
  backbone with a seeded feature permutation and no retrieval. We bypass
  the wrapper that concatenates query and training rows before preprocessing.
  Constant columns and target standardization use training rows only.
  The classification temperature is 0.9. This is a single-pass protocol.
* [Kumo Tabular Large](https://huggingface.co/nvidia/Kumo-Tabular) follows
  the same single-estimator procedure as Small and Medium.
* [TabFM 1.0](https://huggingface.co/google/tabfm-1.0.0-pytorch) uses the
  Google PyTorch 1.0.0 weights and the SDM default recipe, one estimator.
  The two weight files together require about 13.15 GB of storage.

[Paired results](v3_comparison.csv) and [per-table differences](v3_datasets.csv)
use OOD minus default **configuration** on the same OOD rows. A negative
difference favors the specialized preset. Each table contributes once after
averaging task and seed losses. The all-family panel pools tasks within
tables. The two-sided signed-rank tests use Holm adjustment across all
28 exploratory panels together. The intervals are pointwise, paired,
whole-table bootstrap intervals. The leaderboard retains Ridge and Logistic
as its references. Run python metrics.py to rebuild from published scores.

### Reproducing the additional runs

Review the model cards, including the [TabPFN-3](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE)
and [TabFM](https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE)
research licenses, before using the opt-in download. No weights are included.
Use the earlier CPU environment with the SDM packages below. Run from the
repository root. Keep v3 dependencies out of the v2 environment.

~~~sh
python fetch_extra.py --research
git clone https://github.com/limix-ldm/LimiX.git runs/newfm/limold
git -C runs/newfm/limold checkout bba544844c2191ad5b08141b8eb8780c6a5740e1
python -m pip install --target runs/v3lib --no-deps tabpfn==10.5.0 joblib==1.5.2 skrub==0.10.0 matplotlib==3.11.2 seaborn==0.13.2 lightgbm==4.7.0 contourpy cycler fonttools kiwisolver pillow pyparsing
(
  export PYTHONPATH="runs/v3lib:runs/newfm/limold:runs/fmlib:${PYTHONPATH}"
  export HF_HUB_OFFLINE=1 TABPFN_DISABLE_TELEMETRY=1
  python check_v3.py
  for kind in v3 v3ood limix tabfm; do
    for problem in regression classification; do
      python more_models.py "$kind" "$problem"
    done
    python seed_run.py "$kind"
  done
)
~~~

Run the Kumo Large commands in the SDM environment alongside Medium as
shown below. Finish all single-seed runs before more_publish.py and all
repeated runs before seed_stats.py. Published CSVs suffice to rebuild the
pages without downloading models.

## Additional foundation models in v0.18

* [Orion-MSP v1.0](https://huggingface.co/Lexsi/Orion-MSP) adds a classification
  architecture. The upstream default v1.0 weights match the pinned source.
  CPU inference uses one estimator with AMP disabled. Resetting the PyTorch
  generator before each prediction pairs random attention draws across the
  original and boundary-control queries.
* [Kumo Tabular Medium](https://huggingface.co/nvidia/Kumo-Tabular) uses the same
  evaluation protocol as Small with separate medium-sized weights.
* [TabDPT-1.2](https://huggingface.co/Layer6/TabDPT) uses the matching 1.2.0
  package in an isolated directory. Keep TabDPT-1.3 on 1.3.2. Differences
  between versions reflect both inference code and weights.

After installing the dependencies below, prepare the two additional packages
before running the roster and seed commands. Use separate processes for the
two TabDPT versions.

~~~sh
python -m pip install --target runs/dpt12lib --no-deps tabdpt==1.2.0
python -m pip install --target runs/orionlib --no-deps git+https://github.com/Lexsi-Labs/Orion-MSP.git@c89aea6dc425bc701a9557fdd53e3dc3d766f983
export PYTHONPATH="runs/orionlib:${PYTHONPATH}"
~~~

## Local foundation models in v0.17

[Kumo Tabular Small](https://huggingface.co/nvidia/Kumo-Tabular) uses one
estimator, numeric encoded inputs and mean predicted quantiles for regression.
[Mitra-v2 ICL](https://huggingface.co/autogluon/mitra-classifier-2) uses the
frozen AutoGluon Tab2D backbone with separate [regression weights](https://huggingface.co/autogluon/mitra-regressor-2).
It drops constant columns and uses the most probable bin center for regression.
This deterministic CPU configuration omits fine-tuning, mirroring, permutations
and ensembling. Only Kumo reruns inference for seeds 17 and 2025.
Both use the same small-table splits as TabDPT. See [adapters](recent_fm.py)
and [pinned checkpoints](fm_weights.json). No benchmark data leaves the machine
during these predictions.

For these two models add the following packages to the existing Python 3.12
CPU environment (torch 2.8.0). Only the standalone Mitra modules from the
AutoGluon wheel are used. Run from the project root before the roster commands.

~~~sh
python -m pip install --target runs/fmlib --no-deps structured-data-models==0.4.0 pyarrow==27.0.0 jinja2==3.1.6 markupsafe==3.0.4 autogluon.tabular==1.6.0 einx==0.3.0 frozendict==2.5.1
export PYTHONPATH="runs/fmlib:${PYTHONPATH}"
~~~

## Dataset-level Elo

Choose Elo · 数据集对局 to inspect [ratings](elo_summary.csv) or the
[per-table results](elo_datasets.csv). For each panel and roster, average
OOD losses over tasks and three seeds within each dataset. Each pair plays
once per table. Lower loss wins, differences rounded to zero at 12 decimals
score half a point. A single-table selection shows local losses and outcomes
while retaining the global ratings for that panel.

Fit batch Bradley–Terry ratings with base 10, scale 400 and mean 1500.
One synthetic draw per pair keeps ratings finite and is excluded from the
displayed counts. The 95% percentile intervals use 1,000 whole-table
bootstrap samples, seed 42. Single-table panels have no interval. Ratings
are relative to each panel and do not measure error magnitude. Rebuild
with python metrics.py using the published seed_scores.csv.

## Training seeds and paired comparisons

Choose 多种子 · 显著性 to see fixed-split OOD results. The default single-seed
view remains unchanged. The alternative TabPFN-v2 checkpoint IDs wyl4o83o
(regression) and gn2p4bpt (classification) are shown as task-specific
alternative weights. Their CSV identifiers remain stable.

For all 771 tasks, seed 42 comes from the published evaluations. Seeds 17
and 2025 rerun training or inference with identical query sets and frozen
weights. Deterministic methods reuse the published value (fixed=True).
Thirteen regression MLP fits reached the existing iteration cap in the two
new runs. Their predictions are retained. No resampling of the feature split, audit or IID controls is involved.
All statistics refer to OOD NRMSE for regression and OOD log loss for
classification. [Task-level seed scores](seed_scores.csv) and
[panel-level comparisons](seed_summary.csv) use unrounded values before display.

Average tasks within each table, then tables equally. Report the sample
standard deviation of the three panel means. Average paired differences
over seeds within table against Ridge or Logistic. Negative favors the
candidate. The 95% paired percentile interval resamples tables 10,000 times
with replacement (seed 42). It is a pointwise interval for the mean difference.

Round differences to 12 decimal places for W/T/L and two-sided signed-rank
tests. Discard zeros, assign midranks, and compute the exact conditional sign
distribution by subset-sum counting on doubled ranks. All-zero differences
give p=1. Omit tests and intervals with one table. Holm adjustment covers
all non-reference comparisons within the selected panel and roster.
Searching across panels is exploratory. Independent tables and symmetric
null differences are assumptions. Shared data sources can undermine
independence. Three seeds give limited precision for training variability.

After reproducing the earlier panels, use the same CPU dependencies and
checkpoints listed below. Regenerate the repeated results with

~~~sh
for kind in base trees tabpfn pfn tabicl icl1 icl11 dpt kumo kumo_medium kumo_large orion; do
  python seed_run.py "$kind"
done
PYTHONPATH="runs/dpt12lib:${PYTHONPATH}" python seed_run.py dpt12
python seed_stats.py
python metrics.py
~~~

## Extended model roster (default)

Select the original roster to reproduce the v0.13 panels described below.
Full regression now compares 20 baselines. Small regression compares 33
configurations. All classification panels compare 31. Multiple versions of
one architecture count separately. The additional [weights](extra_weights.json)
are pinned by repository revision and SHA-256. They are not redistributed.
Pretraining overlap with benchmark tables is unknown.

* Added TabDPT 1.3 for both problems, TabICL v1 and v1.1 for classification,
  and alternate TabPFN v2 weights gn2p4bpt (classification) and wyl4o83o
  (regression). CPU, single estimator or forward prediction, seed 42.
* See [model definitions](more_models.py) and guide section 13 for the
  additional 11 regression and 9 classification baselines. LinearSVR uses
  squared epsilon-insensitive loss and the primal solver. Classification MLP
  uses up to 3000 iterations. All feature transforms fit on training rows.
* [Added scores](extra_scores.csv) are stored once per task, model and track.
  The [extended summary](extended_summary.csv) uses the same scope and
  selection keys as the offline page. Ranks are recomputed within each panel.
  Original CSV reports retain the earlier rosters.

Use the CPU environment below plus tabdpt==1.3.2, faiss-cpu==1.12.0,
omegaconf==2.3.0 and safetensors==0.6.2. With all frozen splits available,
download five checkpoints to runs/extra and eight to runs/newfm. Run

~~~sh
python fetch_extra.py
for problem in regression classification; do
  for kind in base pfn dpt kumo kumo_medium kumo_large mitra; do
    python more_models.py "$kind" "$problem"
  done
  PYTHONPATH="runs/dpt12lib:${PYTHONPATH}" python more_models.py dpt12 "$problem"
done
python more_models.py orion classification
python more_models.py icl1 classification
python more_models.py icl11 classification
python more_publish.py
python metrics.py
~~~

## Joint violations and 2D convex hulls

Joint tasks cross two independently chosen 70% training cuts. Train on the
intersection and test only rows beyond both cuts. Hull tasks train on the
central 60% by standardized radius (including ties) plus one anchor for each
marginal extreme. Only exterior points are scored. Both registered coordinates
stay in range on hull tasks. Other predictors may shift. The hull is defined
in the registered plane. See section 12 of the guide for the exact geometry.

The IID comparison resamples the union of training and retained test rows.
Matched removes both axes. Core requires both individual ablations to pass
for the same probe. Only one binary classification task per family passes
Core. Five MLP fits reached their iteration limit and predictions were retained.

With the same CPU environment and four checkpoints as below, run

~~~sh
for kind in base audit tabicl tabpfn; do
  python geometry_run.py "$kind"
done
python geometry_publish.py
python metrics.py
~~~

The geometry_*.csv files supplement the earlier manifests and summaries.
Use geometry_scores.csv with a single scope per comparison. Small regression
includes the same baseline runs as full on eligible tables, with ranks
recomputed against the two extra models. geometry_splits.csv stores zero-based
test IDs, IID test IDs, distances and clipping coordinates. Recreate training
IDs with geometry.plans because some rows are excluded from both sets.

## Distance-based difficulty

Switch the distance selector to four fixed tiers. These replace only the
three relative distance columns. Each query is graded by its distance beyond
the training interval divided by the training IQR of the split coordinate.
For composition take the smaller IQR-scaled move to an observed value on the
opposite side of either cut. If any required IQR is zero the row is ungraded
and still contributes to overall OOD. The original clipping rule is unchanged.

| Tier | Distance |
|---|---|
| Mild | (0, 0.25] |
| Moderate | (0.25, 0.5] |
| Hard | (0.5, 1] |
| Extreme | (1, infinity) |

Each nonempty task bin contributes its own NRMSE or log loss before table
averaging. Counts are row occurrences across tasks, not independent samples.
The tiers describe geometry. A change in table coverage can affect comparisons.
See [row assignments](difficulty_splits.csv) and [task scores](difficulty_scores.csv).
Read distance_iqr with round-trip precision when reproducing threshold assignments.
Seven MLP fits reached the existing iteration cap and their predictions are retained.
Use the CPU environment and four checkpoints under runs/ described below.

~~~sh
for problem in classification regression; do
  for kind in base tabicl tabpfn; do
    python difficulty.py "$problem" "$kind"
  done
done
python difficulty_publish.py
python metrics.py
~~~

## Core Benchmark

The default view retains every task. Select Core to compare Natural and
Matched on the same 313 tasks (261 regression and 52 classification).
The core counts for one tail, both tails, projection, composition, joint and hull
are 82/39/69/42/19/10 for regression and 19/9/18/4/1/1 for classification.

Run `python core.py` with the cached datasets, split manifests and existing
regression audits, then `python metrics.py`. No leaderboard scores or held-out
targets enter the filter. [Audit records](core_audit.csv) contain per-task
decisions and [summary](core_summary.csv) contains table-weighted scores.

* Require 15 natural test rows, 10 matched rows and at least 25% retention.
* Require one probe to reduce out-of-fold error by at least 5% against both
  the fold constant and the reduced model. Regression uses RMSE, Ridge and
  a 50-tree forest. Classification uses log loss, logistic regression and
  a 50-tree forest with up to five stratified folds capped by minimum class size.
* For composition use the weaker of two separate axis ablations per probe.
  Product gain measures relative linear-probe error reduction after adding
  the raw product and is diagnostic only. Both axes can help additively.
* Thresholds are exploratory. The subset favors patterns detectable by
  the probes and cannot establish that extrapolation is necessary.
  Binary composition retains just one table. No cross-table interval
  is displayed for a metric supported by only one table.

## Compositional extrapolation

Hold out one of four joint regions defined by the two registered axes at
their full-table medians (ties low). Train on the other three regions,
with at least three rows each and 15 total. Only score held rows within
training bounds on every encoded input. Require ten queries and at least
two training examples per class. See section 9 of the guide for distance,
clipping and matching. Marginal range coverage does not establish interaction
effects. With no other features, Matched equals Natural.

Use composition_coverage.csv for thresholds and exclusions. Training rows
exclude the entire held region, including discarded queries. In
composition_splits.csv the two zero-based test lists are independent.
Reconstruct IID training from the union of training and retained queries
minus iid_test_row. The regression, small and classification CSVs contain
task scores, with table-weighted means in composition_summary.csv.
Three MLP fits hit the 500-iteration cap and their predictions are retained.

With the CPU dependencies and checkpoints below in runs/, execute

~~~sh
python composition.py regression
python composition.py classification
for m in tabicl tabpfn; do
  python external.py "$m" runs/"$m"*regressor*.ckpt "runs/comp-$m" --device cpu --estimators 1 --max-rows 600 --composition
  python classification.py --composition --model "$m"
done
python composition_publish.py
python metrics.py
~~~

## Classification

Choose classification, binary or multiclass on the same offline leaderboard.
The classification panel uses 12 tables (8 binary, 4 multiclass), some shared
with regression, and eight models. [Registry and runner](classification.py)
specify the labels and predictors. Ten tables come from pydataset and two
from scikit-learn. No regression labels are discretized for these tasks.

| Feature split | Natural | Matched |
|---|---:|---:|
| One tail | 45 | 43 |
| Both tails | 23 | 22 |
| Projection | 42 | 40 |
| Joint | 27 | 14 |
| Hull | 10 | 9 |
| Composition | 41 | 40 |

We freeze the feature split before checking class support. Three glass
tasks have fewer than two training examples in at least one class and are
excluded. Retain single-class queries for log loss and omit their undefined
AUC. The IID reference is stratified with the same training size and seed 42.
The classification track uses a class-coverage check, not the regression
feature-ablation filter. Repeated subjects may span splits.

Rank by mean negative log probability of the true class (natural log,
probability floor 1e-15). Distance bands and clipping gain also use log loss.
Balanced accuracy, macro F1 and one-vs-rest AUC average over classes present
in the query set. Aggregate tasks within each table before averaging across
tables. Each metric uses its own available tables. The same bootstrap as
regression is used. This single-seed pilot has no pretraining overlap audit.

[Coverage](class_coverage.csv) · [Splits](class_splits.csv) · [Scores](class_scores.csv)
· [Summary](class_summary.csv)

Use the model package versions in the CPU instructions below. Put
[tabicl-classifier-v2-20260212.ckpt](https://huggingface.co/jingang/TabICL)
and [tabpfn-v2-classifier-finetuned-zk73skhh.ckpt](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)
in runs/. The runner checks SHA-256 before loading. Each uses one CPU estimator.

```sh
export TABPFN_DISABLE_TELEMETRY=1
python classification.py
python classification.py --model tabicl
python classification.py --model tabpfn
python class_publish.py
python metrics.py
python -m unittest
```

## Regression

## Additional task families

Use the first leaderboard selector to switch protocols. Each family is
scored separately. The original 164 tasks and all their scores are frozen.

| Family | Tables | Natural | Matched | Small natural | Small matched |
|---|---:|---:|---:|---:|---:|
| Single axis, one tail | 50 | 164 | 142 | 132 | 110 |
| Single axis, both tails | 49 | 81 | 70 | 65 | 54 |
| Projection | 32 | 128 | 119 | 96 | 87 |
| Joint | 29 | 81 | 66 | 53 | 38 |
| Hull | 26 | 26 | 24 | 18 | 16 |
| Composition | 27 | 103 | 103 | 71 | 71 |

For both tails, take whole levels closest to 15% of the rows first from
the bottom and then the top. Train once on the center and pool both tails.
Require 15 training and 8 total test rows. MASS/petrol has only 7 test rows.
Define bands separately per tail, clipping to the corresponding train edge.

For each table with two registered axes, standardize the pair on unlabeled
full-table inputs to define the split geometry only. Project onto unit sum
and difference directions. Round to 10 decimals for grouping ties, then
hold out either end as in the one-sided protocol. Predict on original inputs.
Clip by orthogonal projection to the training boundary in standardized space.
Match on the perpendicular coordinate and the remaining columns. Audit by
dropping the projected coordinate after rotation. This protocol can include
marginal feature shifts. It does not isolate unseen combinations.

[Summary](expanded_summary.csv) · [Scores](expanded.csv) · [Small panel](expanded_small.csv)
· [Split manifest](expanded_splits.csv) · [Training-fold audit](expanded_audit.csv)

The nine baselines cover all eligible tables. The 11-model panel includes
tables up to 600 rows with the same weights as the original CPU suite.
Ten MLP fits reached the iteration cap. Scores retain those fits.
Matched results require ten eligible rows in total and can contain one tail.
These are overlapping tasks, not independent datasets.

To reproduce the additional files after installing the baseline and checkpoint
dependencies below, use the same local weights in runs/ and new output folders.

```sh
python expanded.py
python expanded_audit.py
export TABPFN_DISABLE_TELEMETRY=1
python external.py tabicl runs/tabicl-regressor-v2-20260212.ckpt runs/ext-tabicl --expanded --device cpu --max-rows 600 --estimators 1
python external.py tabpfn runs/tabpfn-v2-regressor.ckpt runs/ext-tabpfn --expanded --device cpu --max-rows 600 --estimators 1
python expanded_publish.py
python metrics.py
python -m unittest
```

The following results and diagnostics refer to the original one-sided suite.

## Original single-axis, one-sided task validity audit

The offline guide includes a eight-part protocol, equations, a dataset selector
and all [164 audit records](audit.csv). The default leaderboard retains every
task. Two exploratory filters require support from at least one probe or both.
Neither alters the frozen splits or existing predictions.

For each axis and direction [audit.py](audit.py) checks the frozen row IDs.
On training rows only, it uses identical shuffled five-fold splits (seed 42)
for the fold mean, Ridge with fold-specific scaling and a 50-tree forest.
Both probes are refit after dropping the axis. Pool out-of-fold residuals
before calculating RMSE. A probe supports the task if the full model reduces
error by at least 5% against **each** of the fold mean and reduced model.
No support is awarded for undefined ratios.

Of 164 tasks, 68 meet both probes' criteria, 30 meet one and 66 meet neither.
These are exploratory thresholds, not tests of significance. Correlated
predictors can mask incremental value. Random folds can share subjects.
Support concerns the training range only. The audit favors signals learnable
by the two probes and does not establish extrapolability or causal relevance.

## Supplementary analyses

The v0.4 splits and predictions are unchanged. Additional diagnostics remain available as CSV files.

- [Metrics](metrics.csv) average tasks within each table before aggregation.
  P90 and median are across table means. Rank averages within-task ranks.
  Degradation divides raw OOD RMSE by raw IID RMSE after undoing the two
  different training SD normalizations. Report the median of table means.
  Zero IID error gives a missing ratio. Far minus near uses paired bands only.
  Outside error uses labels beyond training extrema. Both omit empty groups
  and report the number of contributing tables.
- [All pairwise comparisons](head_to_head.csv) count strict table wins for
  the first model and show first minus second mean errors with paired
  bootstrap intervals. Ties count in the denominator. Filter dimension=all
  for overall results. [Leave-one-out](influence.csv) recomputes mean error
  and rank after excluding each dataset. Change is new mean minus original.
- [Diagnostics](diagnostics.csv) are computed per task and track. The proxy
  compares five-fold out-of-fold RMSE on training rows alone (shuffled,
  seed 42). Ridge uses fold-wise scaling and the forest uses 50 trees.
  Ridge/forest below 0.95 favors Ridge, above 1.05 favors forest. This
  measures relative predictive fit, not the true function class.
- Distance groups split at a median gap of one training IQR beyond the edge.
  Zero IQR means unknown. This classifies whole tasks, unlike the within-task
  near/middle/far bands. Shift groups use the fraction of queries outside
  the training min/max of any additional encoded column. Single means zero,
  mixed means positive but below half, mostly_multi means at least half.
  New categorical levels can also count. The target mean shift in training
  SD units, test/train SD ratio and out-of-range share are post hoc only.
- Filters can change dataset composition. A table can contribute different
  tasks to several groups. Thresholds are exploratory. Bootstrap intervals
  do not adjust for multiple comparisons or model selection.

### Ridge vs TabPFN-v2 on the natural CPU suite

| Median gap | Tables | Ridge wins | Ridge mean | TabPFN mean | Difference (95% CI) |
|---|---:|---:|---:|---:|---:|
| Below 1 IQR | 42 | 16 | 0.886 | 0.810 | +0.076 [−0.036, 0.200] |
| At least 1 IQR | 21 | 12 | 2.355 | 2.865 | −0.510 [−2.155, 0.859] |

Omitting Ecdat/Labour in the second group changes Ridge to 2.013 and
TabPFN-v2 to 1.942. The reported benchmark retains the table. Both
intervals include zero.

## Results

Dataset-weighted NRMSE, lower is better. Each pair of columns uses the same
tasks for all participating models. The full suite has 50 natural and 44 matched
tables. The CPU suite includes every table with at most 600 cleaned rows
(42 natural, 36 matched). Dashes indicate evaluations outside the run budget.

| Model | Full natural | Full matched | CPU natural | CPU matched |
|---|---:|---:|---:|---:|
| Ridge | 1.230 | 0.944 | 1.252 | 0.940 |
| MLP | 1.248 | 0.837 | 1.323 | 0.867 |
| TabPFN-v2 | — | — | 1.385 | 0.850 |
| TabICLv2 | — | — | 1.472 | 0.926 |
| Forest | 1.469 | 0.975 | 1.587 | 1.014 |
| CatBoost | 1.494 | 0.959 | 1.628 | 1.003 |
| XGBoost | 1.525 | 0.992 | 1.655 | 1.034 |
| Tree | 1.544 | 1.029 | 1.665 | 1.062 |
| KNN | 1.552 | 1.041 | 1.679 | 1.084 |
| Mean | 2.130 | 1.618 | 2.263 | 1.668 |
| Quadratic | 18.759 | 1.934 | 12.112 | 1.476 |

On the CPU suite Ridge has the lowest mean natural error. TabPFN-v2 has the
best average task rank and the lowest matched error. Extreme errors affect the
mean, so inspect [all baseline tasks](tasks.csv) and [CPU tasks](small.csv).
One MLP fit reached the fixed 500-iteration cap.

[Full](paired.csv) and [CPU](small_paired.csv) paired intervals use 10,000
dataset bootstrap draws with replacement, seed 42. Each draw averages
per-table model minus forest errors across the eligible tables for that track.
Negative favors the challenger. Intervals use the 2.5 and 97.5 percentiles.
They omit training seed variability and multiple-testing correction. Prior
exposure of pretrained models to these public tables has not been audited.

## Reproduce

Use Python 3.12 in a clean virtual environment. The first run downloads ten archives from [UCI](https://archive.ics.uci.edu/)
into data/ and checks SHA-256 digests. Subsequent runs work offline.
The other ten datasets ship with pydataset. The benchmark regenerates tasks, splits and summary. The comparison script writes paired.csv.
On macOS install the OpenMP runtime for XGBoost (brew install libomp).

```sh
python -m pip install -r requirements.txt
python bench.py
python compare.py
python diagnostics.py
python audit.py
python metrics.py
python -m unittest
```

## Additional tables

[The extension registry](extension.py) defines the 30 added pydataset tables
by R package, response, axes and controls. They include glass, pulp fiber,
rubber abrasion, rock permeability, ethanol combustion and seismic acceleration.
A few small experiments have only nine natural test rows. Repeated subjects,
sites and time points can occur on both sides. These splits test feature
extrapolation, without any claim of causal identification or future forecasting.

## UCI extension

[Loader and checksums](uci.py) specify source URLs, column order and controls.
The first worksheet alone is used for the power plant. Remove duplicate records
and incomplete rows in the loaded UCI frames. Bike features omit rental
subtotals, apparent temperature and dew point. Seoul includes operating hours
only. Wine uses red wine. These are feature splits, including for seasonal data.

| UCI dataset | Target | Held-out axes |
|---|---|---|
| [Concrete](https://archive.ics.uci.edu/dataset/165) | Strength | Age, cement |
| [Airfoil](https://archive.ics.uci.edu/dataset/291) | Noise | Frequency, velocity |
| [Power plant](https://archive.ics.uci.edu/dataset/294) | Electrical output | Temperature, exhaust vacuum |
| [Yacht](https://archive.ics.uci.edu/dataset/243) | Resistance | Froude number, prismatic coefficient |
| [Auto MPG](https://archive.ics.uci.edu/dataset/9) | MPG | Weight, horsepower |
| [Abalone](https://archive.ics.uci.edu/dataset/1) | Rings | Length, diameter |
| [Bike sharing](https://archive.ics.uci.edu/dataset/275) | Daily rentals | Temperature, humidity |
| [Real estate](https://archive.ics.uci.edu/dataset/477) | Unit price | House age, MRT distance |
| [Seoul](https://archive.ics.uci.edu/dataset/560) | Hourly rentals | Temperature, humidity |
| [Wine quality](https://archive.ics.uci.edu/dataset/186) | Quality score | Alcohol, fixed acidity |

Matched scores require at least ten eligible rows. This excludes 22 tasks
from the matched analysis, leaving 142. Coverage averages eligible tasks only.

## Protocol

- The original ten tables come from [pydataset 0.2.0](https://pypi.org/project/pydataset/0.2.0/).
  The TABLES registry in [bench.py](bench.py) lists the original R package/table,
  target, axes, additional predictors and categorical controls in order.
  See the corresponding R documentation for original studies and terms.
  We omit incomplete rows in selected fields and fix the one-hot vocabulary per table.
- Each axis gives a high and a low task. Keep whole tied levels, choosing the
  boundary closest to 70% training rows. Use all training rows for both tracks.
  Natural scores every held-out row. Matched scores rows whose nearest training
  neighbor has RMS distance at most 0.5 across remaining train-standardized columns.
  Neighbors may repeat. This measures overlap on observed predictors only.
- [Split manifest](splits.csv) uses zero-based positions after cleaning.
  Train on the complement of row within each task. iid_test_row independently
  lists a size-matched random holdout (seed 42). IID scores use the entire random
  holdout and repeat across tracks. Repeated subjects may span splits by design.
- Distance is the gap beyond the training edge divided by training IQR.
  Near, middle and far partition ordered unique held-out levels into thirds.
  Two levels use near and far. One uses near only. Empty metrics are blank.
- Errors use RMSE divided by the corresponding training target population SD.
  Outside selects labels beyond the training range after prediction.
  Gain is 1 minus RMSE divided by RMSE after clipping only the split axis
  to the training edge. Zero denominators yield missing gains. Response is
  mean absolute prediction change in training target SD units.
- Rank models within task and track. Average tasks within table, then weight
  tables equally. This small single-seed pilot does not establish statistical
  significance or isolate causal effects. Some distance bins have very few rows.

Add a fresh scikit-learn compatible regressor to models() to evaluate it.
Keep preprocessing in the fitted pipeline and avoid tuning on these test rows.


## Reproduce the CPU comparison and dashboard

Use the official [TabICLv2](https://huggingface.co/jingang/TabICL) and
[TabPFN-v2](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) regression
checkpoints. Verify their names and SHA-256 digests against [weights.json](weights.json).
Place them under runs/ and use new output directories. No weights are redistributed.

```sh
python -m pip install torch==2.8.0 tabicl==2.2.1 tabpfn==2.2.1
export TABPFN_DISABLE_TELEMETRY=1
python external.py tabicl runs/tabicl-regressor-v2-20260212.ckpt runs/tabicl --device cpu --max-rows 600 --estimators 1
python external.py tabpfn runs/tabpfn-v2-regressor.ckpt runs/tabpfn --device cpu --max-rows 600 --estimators 1
python publish.py
python -m unittest
```

Each checkpoint uses one estimator and seed 42. No sub-sampling is applied
within an eligible table. The other eight tables are untested for these two
models. The original full roster retains nine conventional baselines.
The publisher checks query counts and task identities and recomputes ranks
on the common subset. The dashboard template is [dashboard.html](dashboard.html).
