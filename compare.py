"""Paired dataset bootstrap for differences from the v0.2 forest baseline."""
import numpy as np
import pandas as pd


def compare(df, reference='Forest'):
    result = []
    for track, rows in df.groupby('track'):
        scores = rows.pivot(index=['dataset', 'axis', 'side'], columns='model', values='ood')
        if not np.isfinite(scores.to_numpy()).all():
            raise ValueError('Each model must cover the same tasks with finite scores')
        scores = scores.groupby(level='dataset').mean()
        rng = np.random.default_rng(42)
        sample = rng.integers(len(scores), size=(10000, len(scores)))
        for model in scores:
            if model == reference:
                continue
            diff = (scores[model] - scores[reference]).to_numpy()
            lo, hi = np.quantile(diff[sample].mean(axis=1), [.025, .975])
            result.append(dict(track=track, model=model, reference=reference,
                               delta=diff.mean(), low=lo, high=hi,
                               wins=(diff < 0).sum(), datasets=len(scores)))
    return pd.DataFrame(result)


if __name__ == '__main__':
    compare(pd.read_csv('tasks.csv')).to_csv('paired.csv', index=False, float_format='%.9g')
