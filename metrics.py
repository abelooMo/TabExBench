"""Dataset-weighted summaries and influence checks from frozen results."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

KEY = ['dataset', 'axis', 'side', 'track']


def enrich(scores, desc):
    df = scores.merge(desc, on=KEY, validate='many_to_one', how='left')
    if not df.queries.eq(df.n_test).all():
        raise ValueError('Diagnostic and scored query sets disagree')
    df['degradation'] = df.ood * df.scale_ratio / df.iid.replace(0, np.nan)
    df['far_delta'] = df.far - df.near
    return df


def strata(df):
    for dimension in ['all', 'side', 'proxy', 'distance_group', 'shift']:
        groups = [('all', df)] if dimension == 'all' else df.groupby(dimension)
        for group, part in groups:
            yield dimension, group, part


def summaries(df):
    for dimension, group, part in strata(df):
        for model, scores in part.groupby('model'):
            a = scores.groupby('dataset').mean(numeric_only=True)
            yield dict(dimension=dimension, group=group, model=model,
                       datasets=len(a), tasks=len(scores), mean=a.ood.mean(),
                       median=a.ood.median(), p90=a.ood.quantile(.9),
                       rank=a['rank'].mean(), gain=a.gain.mean(),
                       response=a.response.mean(), iid=a.iid.mean(),
                       median_degradation=a.degradation.median(),
                       far_minus_near=a.far_delta.mean(), band_tables=a.far_delta.count(),
                       outside=a.outside.mean(), outside_tables=a.outside.count())


def comparisons(a):
    indices = np.random.default_rng(42).integers(len(a), size=(10000, len(a)))
    for first, second in combinations(a.columns, 2):
        delta = (a[first] - a[second]).to_numpy()
        lo, hi = np.quantile(delta[indices].mean(1), [.025, .975])
        wins, ties = (delta < 0).sum(), (delta == 0).sum()
        yield dict(first=first, second=second, wins=wins, ties=ties,
                   losses=len(a)-wins-ties, win_rate=wins/len(a),
                   mean_delta=delta.mean(), low=lo, high=hi)


def influence(a):
    for name in a.index:
        remaining = a.drop(index=name).mean()
        for model, value in remaining.items():
            yield dict(removed=name, model=model, mean_without=value,
                       change=value-a[model].mean(), rank_without=remaining.rank()[model])


def main():
    desc = pd.read_csv('diagnostics.csv')
    reports = {'metrics': [], 'head_to_head': [], 'influence': []}
    data = []
    cols = KEY + ['model','ood','iid','rank','near','middle','far','response','gain',
                  'n_test','proxy','shift','distance_group','degradation','outside','far_delta']
    for scope, file in [('full','tasks.csv'), ('small','small.csv')]:
        df = enrich(pd.read_csv(file), desc)
        data.append(df[cols].to_json(orient='records', double_precision=12))
        for track, rows in df.groupby('track'):
            reports['metrics'].extend(dict(scope=scope, track=track, **r) for r in summaries(rows))
            for dimension, group, part in strata(rows):
                scores = part.pivot(index=KEY, columns='model', values='ood')
                if not np.isfinite(scores.to_numpy()).all():
                    raise ValueError('Incomplete model panel')
                a = scores.groupby(level='dataset').mean()
                for key, records in [('head_to_head', comparisons(a)), ('influence', influence(a))]:
                    reports[key].extend(dict(scope=scope, track=track, dimension=dimension,
                                             group=group, **r) for r in records)
    for key, report in reports.items():
        pd.DataFrame(report).to_csv(key+'.csv', index=False, float_format='%.10g')
    template = Path('dashboard.html').read_text()
    Path('index.html').write_text(template.replace('/*DATA*/', '[' + ','.join(data) + ']'))


if __name__ == '__main__':
    main()
