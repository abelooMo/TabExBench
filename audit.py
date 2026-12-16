"""Audit the incremental value of a split axis using only its training rows."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from bench import tables, split, rmse

KEY = ['dataset', 'axis', 'side']


def audit_training(x, y, j):
    folds = list(KFold(5, shuffle=True, random_state=42).split(x))
    baseline = np.empty(len(y))
    for train, valid in folds:
        baseline[valid] = y[train].mean()
    null = rmse(y, baseline)
    result = {'null_rmse': null}
    hits = 0
    for label, estimator in [
        ('ridge', make_pipeline(StandardScaler(), Ridge())),
        ('forest', RandomForestRegressor(n_estimators=50, random_state=42))
    ]:
        errors = []
        for design in (x, np.delete(x, j, axis=1)):
            pred = np.empty(len(y))
            for train, valid in folds:
                estimator.fit(design[train], y[train])
                pred[valid] = estimator.predict(design[valid])
            errors.append(rmse(y, pred))
        full, reduced = errors
        skill = 1-full/null if null else np.nan
        importance = 1-full/reduced if reduced else np.nan
        result.update({label+'_full': full, label+'_reduced': reduced,
                       label+'_skill': skill, label+'_importance': importance})
        hits += int(skill >= .05 and importance >= .05)
    result['support'] = hits
    return result


def audit():
    frozen = pd.read_csv('splits.csv').groupby(KEY)
    for name, x, y, axes in tables():
        for j, axis in enumerate(axes):
            for sign, side in [(1, 'high'), (-1, 'low')]:
                tr, te, edge, _ = split(sign*x[:, j])
                saved = frozen.get_group((name, axis, side))
                np.testing.assert_array_equal(te, saved.row)
                yield dict(dataset=name, axis=axis, side=side, boundary=sign*edge,
                           n_train=len(tr), n_test=len(te), matched=int((saved.gap<=.5).sum()),
                           **audit_training(x[tr], y[tr], j))


if __name__ == '__main__':
    pd.DataFrame(audit()).to_csv('audit.csv', index=False)
