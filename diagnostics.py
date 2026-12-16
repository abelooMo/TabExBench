"""Characterize frozen splits without fitting any model on query labels."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from bench import tables, rmse

KEY = ['dataset', 'axis', 'side', 'track']


def cv_errors(x, y):
    folds = KFold(5, shuffle=True, random_state=42)
    estimators = (make_pipeline(StandardScaler(), Ridge()),
                  RandomForestRegressor(n_estimators=50, random_state=42))
    return [rmse(y, cross_val_predict(model, x, y, cv=folds)) / y.std()
            for model in estimators]


def describe():
    splits = pd.read_csv('splits.csv')
    for name, x, y, axes in tables():
        groups = splits[splits.dataset == name].groupby(['axis', 'side'])
        for (axis, side), part in groups:
            j = axes.index(axis)
            tr = np.setdiff1d(np.arange(len(y)), part.row)
            iid_tr = np.setdiff1d(np.arange(len(y)), part.iid_test_row)
            ridge, forest = cv_errors(x[tr], y[tr])
            ratio = ridge / forest if forest else np.nan
            proxy = ('ridge' if ratio < .95 else 'forest' if ratio > 1.05
                     else 'similar' if np.isfinite(ratio) else 'unknown')
            lo, hi = x[tr].min(0), x[tr].max(0)
            for track, q in [('natural', part), ('matched', part[part.gap <= .5])]:
                if track == 'matched' and len(q) < 10:
                    continue
                te = q.row.to_numpy()
                beyond = (x[te] < lo) | (x[te] > hi)
                assert beyond[:, j].all()
                multi = (beyond.sum(1) > 1).mean()
                dist = q.distance.median() if q.distance.notna().any() else np.nan
                scale = y[tr].std()
                yield dict(dataset=name, axis=axis, side=side, track=track,
                           queries=len(te), ridge_cv=ridge, forest_cv=forest, proxy=proxy,
                           median_iqr=dist, distance_group='unknown' if np.isnan(dist) else
                           'extreme' if dist >= 1 else 'mild',
                           multi_fraction=multi, shift='single' if multi == 0 else
                           'mostly_multi' if multi >= .5 else 'mixed',
                           target_shift=(y[te].mean()-y[tr].mean())/scale,
                           target_sd_ratio=y[te].std()/scale,
                           outside_fraction=((y[te]<y[tr].min()) | (y[te]>y[tr].max())).mean(),
                           scale_ratio=scale/y[iid_tr].std())


if __name__ == '__main__':
    pd.DataFrame(describe()).to_csv('diagnostics.csv', index=False, float_format='%.12g')
