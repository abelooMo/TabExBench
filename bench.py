"""TabExBench v0.4: deterministic two-sided regression tasks."""
import tarfile
from extension import EXTRA
from uci import uci_tables
from scipy.spatial.distance import cdist
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor

from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

# Target, split axes, additional numeric predictors, categorical controls
TABLES = {
    'MASS/Rabbit': ('BPchange', 'Dose', '', 'Animal Treatment'),
    'lme4/sleepstudy': ('Reaction', 'Days', '', 'Subject'),
    'MASS/whiteside': ('Gas', 'Temp', '', 'Insul'),
    'MASS/crabs': ('BD', 'FL CW', 'RW CL', 'sp sex'),
    'MASS/birthwt': ('bwt', 'age lwt', 'smoke ht ui', ''),
    'MASS/Cars93': ('MPG.city', 'Weight Horsepower', 'EngineSize Length', ''),
    'datasets/airquality': ('Ozone', 'Temp Wind', 'Solar.R', ''),
    'datasets/quakes': ('stations', 'depth mag', 'lat long', ''),
    'car/Prestige': ('prestige', 'income education', 'women', ''),
    'ggplot2/mpg': ('hwy', 'displ', 'year cyl', 'drv'),
}


def tables():
    yield from uci_tables()
    archive = distribution('pydataset').locate_file('pydataset/resources.tar.gz')
    with tarfile.open(archive) as tar:
        for name, (target, axes, extra, cats) in (TABLES | EXTRA).items():
            path = f'resources/rdata/csv/{name}.csv'
            df = pd.read_csv(tar.extractfile(path), index_col=0)
            cols = axes.split() + extra.split() + cats.split()
            df = df[cols + [target]].dropna()
            x = pd.get_dummies(df[cols], columns=cats.split(), dtype=float)
            yield name, x.to_numpy(float), df[target].to_numpy(float), axes.split()


def split(v):
    """Signed coordinate, increasing toward the held-out tail."""
    levels, counts = np.unique(v, return_counts=True)
    k = np.argmin(abs(counts.cumsum()[:-1] - .7 * len(v)))
    boundary = levels[k]
    train = np.flatnonzero(v <= boundary)
    test = np.flatnonzero(v > boundary)
    bins = np.array_split(levels[k+1:], 3)
    labels = {value: label for label, group in zip(
        ('near', 'middle', 'far') if len(levels)-k > 3 else
        ('near', 'far', 'middle'), bins) for value in group}
    return train, test, boundary, np.array([labels[t] for t in v[test]])


def match(train, test, j):
    scaler = StandardScaler().fit(np.delete(train, j, axis=1))
    a, b = [scaler.transform(np.delete(x, j, axis=1)) for x in (train, test)]
    # Bound memory independently of query count.
    indices, gaps = [], []
    for start in range(0, len(b), 128):
        dist = cdist(b[start:start+128], a)
        indices.extend(dist.argmin(1))
        gaps.extend(dist.min(1) / np.sqrt(a.shape[1]))
    return np.array(indices), np.array(gaps)


def models():
    return {
        'XGBoost': XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05,
                                 tree_method='hist', n_jobs=1, random_state=42),
        'CatBoost': CatBoostRegressor(iterations=200, depth=6, learning_rate=0.05,
                                      random_seed=42, thread_count=1, verbose=False,
                                      allow_writing_files=False),
        'MLP': TransformedTargetRegressor(
            transformer=StandardScaler(),
            regressor=make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(64, 64), early_stopping=True, validation_fraction=.2,
                max_iter=500, n_iter_no_change=20, random_state=42))),
        'Mean': DummyRegressor(),
        'Ridge': make_pipeline(StandardScaler(), Ridge()),
        'Quadratic': make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge()),
        'KNN': make_pipeline(StandardScaler(), KNeighborsRegressor()),
        'Tree': DecisionTreeRegressor(min_samples_leaf=3, random_state=42),
        'Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    }


def rmse(y, p):
    return np.sqrt(np.mean((y-p)**2)) if len(y) else np.nan


def evaluate(name, x, y, j, axis, sign, manifest, factory=models):
    v = sign*x[:, j]
    tr, te, edge, bands = split(v)
    iqr = np.diff(np.percentile(v[tr], [25, 75]))[0]
    distance = (v[te]-edge)/iqr if iqr else np.full(len(te), np.nan)
    nn, gap = match(x[tr], x[te], j)
    clipped = x[te].copy()
    clipped[:, j] = sign*edge
    order = np.random.default_rng(42).permutation(len(y))
    a, b = order[:len(tr)], order[len(tr):]
    task = dict(dataset=name, axis=axis, side='high' if sign == 1 else 'low')
    for i, row in enumerate(te):
        manifest.append(dict(**task, row=row, band=bands[i], distance=distance[i],
                             neighbor=tr[nn[i]], gap=gap[i], iid_test_row=b[i]))
    yield from score(x, y, tr, te, clipped, bands, gap, a, b, task, factory)


def score(x, y, tr, te, clipped, bands, gap, a, b, task, factory):
    scale = y[tr].std()
    for model, reg in factory().items():
        iid = reg.fit(x[a], y[a]).predict(x[b])
        reg.fit(x[tr], y[tr])
        p, c = reg.predict(x[te]), reg.predict(clipped)
        for track, mask in [('natural', gap >= 0), ('matched', gap <= .5)]:
            if track == "matched" and mask.sum() < 10:
                continue
            truth = y[te][mask]
            pred = p[mask]
            error = rmse(truth, pred)
            base = rmse(truth, c[mask])
            outside = (truth < y[tr].min()) | (truth > y[tr].max())
            record = dict(**task, model=model, track=track, n_train=len(tr),
                          n_test=len(truth), coverage=mask.mean(), mean_gap=gap[mask].mean(),
                          iid=rmse(y[b], iid)/y[a].std(), ood=error/scale,
                          gain=1-error/base if base else np.nan,
                          response=np.abs(pred-c[mask]).mean()/scale,
                          n_outside=outside.sum(), outside=rmse(truth[outside], pred[outside])/scale)
            for band in ('near', 'middle', 'far'):
                idx = mask & (bands == band)
                record[band] = rmse(y[te][idx], p[idx])/scale
                record['n_'+band] = idx.sum()
            yield record


def main(factory=models, out=Path(".")):
    rows, manifest = [], []
    for name, x, y, axes in tables():
        for j, axis in enumerate(axes):
            for sign in (1, -1):
                rows.extend(evaluate(name, x, y, j, axis, sign, manifest, factory))
    report(pd.DataFrame(rows), manifest, out)


def report(df, manifest, out):
    out.mkdir(exist_ok=True)
    df['rank'] = df.groupby(['dataset','axis','side','track']).ood.rank()
    keys = ['track','model']
    metrics = ['ood','rank','gain','response','coverage']
    avg = df.groupby(keys+['dataset'])[metrics].mean().groupby(level=keys).mean()
    avg = avg.join(df.groupby(keys).size().rename('tasks')).sort_values(['track','ood'])
    for file, frame in [('tasks', df), ('splits', pd.DataFrame(manifest)), ('summary', avg.reset_index())]:
        frame.to_csv(out / (file+'.csv'), index=False, float_format='%.9g')
    print(avg.round(3))


if __name__ == '__main__':
    main()
