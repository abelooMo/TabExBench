# TabExBench

How much does a regression model gain from seeing a feature beyond its training range?
This pilot compares nine baselines on 72 one-sided tasks from 20 real tables (v0.3).

## Reproduce

Use Python 3.12 in a clean virtual environment. The first run downloads ten archives from [UCI](https://archive.ics.uci.edu/)
into data/ and checks SHA-256 digests. Subsequent runs work offline.
The other ten datasets ship with pydataset. The benchmark regenerates tasks, splits and summary. The comparison script writes paired.csv.
On macOS install the OpenMP runtime for XGBoost (brew install libomp).

```sh
python -m pip install -r requirements.txt
python bench.py
python compare.py
python -m unittest
```

## Pilot results

Mean normalized RMSE across datasets, lower is better. See [summary](summary.csv)
for rank, clipping gain and coverage.

| Model | Natural | Matched |
|---|---:|---:|
| MLP | 0.995 | 0.879 |
| CatBoost | 1.034 | 0.946 |
| Random forest | 1.050 | 0.959 |
| XGBoost | 1.074 | 0.988 |
| Decision tree | 1.114 | 1.019 |
| KNN | 1.143 | 1.054 |
| Ridge | 1.188 | 1.054 |
| Mean | 1.800 | 1.714 |
| Quadratic ridge | 22.591 | 2.591 |

MLP has the smallest mean error on both tracks, although its average clipping
gain is negative. One MLP fit reached the 500-iteration cap. We retained
the result under the fixed budget. The MLP uses two 64-unit hidden layers,
standardized inputs and targets, and early stopping on 20% of training rows.
Both boosting models use 200 rounds, depth 6 and learning rate 0.05.

[Paired comparisons](paired.csv) subtract the v0.2 random forest baseline
from each model within each dataset after averaging tasks. Negative favors
the challenger. We resample 20 datasets with replacement 10,000 times
(seed 42) and report the 2.5th and 97.5th percentiles. Wins count tables
with lower error. The MLP difference is -0.056 [-0.196, 0.103] on natural
and -0.080 [-0.157, -0.004] on matched. Intervals are exploratory, without
multiple-comparison correction or variation over training seeds.

Quadratic ridge has
an extreme natural error on Seoul humidity (NRMSE above 1500). The raw
average retains this failure. See average ranks and [individual tasks](tasks.csv)
for context. Compare matched and natural scores cautiously because the query
populations differ.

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

Matched scores require at least ten eligible rows. High MRT distance retains
only three, leaving 71 matched tasks and all 72 natural tasks. Coverage in
the summary averages eligible tasks only. See the split manifest for all gaps.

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


## Optional local checkpoints

Install the corresponding model package separately and supply a compatible
regression checkpoint. These experimental adapters have not been validated
with weights. Neither model is included in the published scores.

```sh
python external.py tabicl /path/to/regressor.ckpt runs/tabicl
python external.py tabpfn /path/to/regressor.ckpt runs/tabpfn
```

Each call uses eight estimators, seed 42, CUDA by default (override with
--device cpu), and a new output directory. Compare the resulting splits.csv
to the published manifest before pooling task scores. Ranks in a standalone
run only reflect that run. Record package versions and checkpoint hashes.
