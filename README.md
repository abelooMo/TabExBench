# TabExBench

How much does a regression model gain from seeing a feature beyond its training range?
This pilot compares six baselines on 32 one-sided tasks from ten real tables.

## Reproduce

Use Python 3.12 in a clean virtual environment. Installation includes the data archive.
The benchmark runs offline and regenerates the three CSV files.

```sh
python -m pip install -r requirements.txt
python bench.py
python -m unittest
```

## Pilot results

Mean normalized RMSE across datasets, lower is better. See [summary](summary.csv)
for rank, clipping gain and coverage.

| Model | Natural | Matched |
|---|---:|---:|
| Ridge | 0.980 | 0.925 |
| Random forest | 1.117 | 0.975 |
| Decision tree | 1.157 | 1.020 |
| KNN | 1.226 | 1.077 |
| Quadratic ridge | 1.724 | 1.648 |
| Mean | 1.903 | 1.794 |

Ridge has the lowest average natural error, yet its average clipping gain
is negative. Inspect [individual tasks](tasks.csv) before interpreting averages.
A small clipped error can amplify negative gains.

## Protocol

- Data come from [pydataset 0.2.0](https://pypi.org/project/pydataset/0.2.0/).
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
