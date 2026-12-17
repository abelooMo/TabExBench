"""Additional feature-only tasks evaluated separately from the frozen axis suite."""

import numpy as np
import pandas as pd
from bench import match, models, score, split, tables

KEY = ['family','dataset','axis','side']


def central(v):
    levels, counts = np.unique(v, return_counts=True)
    if len(levels) < 3:
        return None
    # Keep at least one whole level in each tail and one in the center.
    left = np.argmin(abs(counts.cumsum()[:-2] - .15*len(v))) + 1
    right = np.argmin(abs(counts[::-1].cumsum()[:len(levels)-left-1] - .15*len(v))) + 1
    inside = (v >= levels[left]) & (v <= levels[-right-1])
    return np.flatnonzero(inside), np.flatnonzero(~inside)


def geometry(x, axes):
    for j, axis in enumerate(axes):
        v = x[:, j]
        selected = central(v)
        if selected is None:
            continue
        tr, te = selected
        if len(tr) < 15 or len(te) < 8:
            continue
        clipped = x[te].copy()
        clipped[:, j] = v[te].clip(v[tr].min(), v[tr].max())
        yield 'central', axis, 'both', v, tr, te, clipped, x, j

    if len(axes) != 2:
        return
    scale = x[:, :2].std(0)
    z = (x[:, :2]-x[:, :2].mean(0))/scale
    for sign, op in [(1, '+'), (-1, '-')]:
        direction = np.array([1., sign])/np.sqrt(2)
        v = z @ direction
        coords = x.copy()
        coords[:, 0] = v
        coords[:, 1] = z @ np.array([-direction[1], direction[0]])
        for s, side in [(1, 'high'), (-1, 'low')]:
            tr, te, _, _ = split(s*v.round(10))
            edge = v[tr].max() if s == 1 else v[tr].min()
            clipped = x[te].copy()
            clipped[:, :2] += (edge-v[te])[:, None]*direction*scale
            yield 'projection', op.join(axes), side, v, tr, te, clipped, coords, 0


def task_rows(name, x, y, axes, factory, manifest):
    for family, axis, side, v, tr, te, clipped, coords, j in geometry(x, axes):
        task = dict(family=family, dataset=name, axis=axis, side=side)
        lo, hi = v[tr].min(), v[tr].max()
        delta = v[te]-v[te].clip(lo, hi)
        assert np.all(delta != 0) and y[tr].std() > 0
        bands = np.empty(len(te), dtype='U6')
        levels = v[te].round(10) if family == 'projection' else v[te]
        for direction in [-1, 1]:
            mask = delta*direction > 0
            ordered = np.unique(levels[mask]*direction)
            labels = ['near','far'] if len(ordered)==2 else ['near','middle','far']
            for label, group in zip(labels, np.array_split(ordered, len(labels))):
                bands[mask & np.isin(levels*direction, group)] = label
        nn, gap = match(coords[tr], coords[te], j)
        order = np.random.default_rng(42).permutation(len(x))
        a, b = order[:len(tr)], order[len(tr):]
        if manifest is not None:
            manifest.append(pd.DataFrame(dict(**task, row=te, tail=np.where(delta>0,'high','low'),
                band=bands, coordinate=v[te], boundary=np.where(delta>0,hi,lo),
                neighbor=tr[nn], gap=gap, iid_test_row=b)))
        for record in score(x,y,tr,te,clipped,bands,gap,a,b,task,factory):
            record['scale_ratio'] = y[tr].std()/y[a].std()
            yield record


def run(factory=models, output='expanded.csv', limit=None):
    rows, manifest = [], [] if limit is None else None
    for name,x,y,axes in sorted(tables(),key=lambda t:len(t[2])):
        if limit and len(y)>limit:
            continue
        print(name, flush=True)
        rows.extend(task_rows(name,x,y,axes,factory,manifest))
    df = pd.DataFrame(rows)
    df['rank'] = df.groupby(KEY+['track']).ood.rank()
    df.to_csv(output,index=False,float_format='%.10g')
    if manifest is not None:
        pd.concat(manifest).to_csv('expanded_splits.csv',index=False,float_format='%.16g')


if __name__ == '__main__':
    run()
