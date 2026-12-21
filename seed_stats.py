"""Paired inference over tables after averaging fixed-split training repeats."""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from core import KEY
from difficulty_publish import frozen
from seed_run import SEEDS, KINDS, CLASS_ONLY

JOIN = KEY+['track','model']
COLS = ['seed_'+str(seed) for seed in SEEDS]
FIXED = {'classification':{'Prior','Logistic','KNN','GaussianNB','LDA','Spline-Logit','Mitra-v2 ICL'},
         'regression':{'Mean','Ridge','Quadratic','KNN','Lasso','ElasticNet','BayesianRidge',
                       'Huber','Spline-Ridge','Median','Mitra-v2 ICL'}}


def publish():
    blocks = [frozen(p) for p in FIXED]
    blocks.extend(pd.read_csv(f) for f in ['extra_scores.csv','geometry_scores.csv'])
    base = pd.concat(blocks)[JOIN+['ood','n_test']].drop_duplicates(JOIN)
    base = base.rename(columns={'ood':'seed_42'})
    repeated = pd.concat([pd.read_csv(f'runs/seed-{kind}-{problem}.csv')
                          for kind in KINDS for problem in FIXED
                          if not (problem=='regression' and kind in CLASS_ONLY)])
    runs = repeated.pivot(index=JOIN+['n_test'],columns='seed',values='ood').add_prefix('seed_')
    panel = base.merge(runs.reset_index(),on=JOIN+['n_test'],how='outer',validate='one_to_one')
    fixed = np.array([m in FIXED[p] for p,m in zip(panel.problem,panel.model)])
    for col in COLS[1:]:
        if not np.array_equal(panel[col].isna(),fixed):
            raise ValueError('Missing or misaligned repeats')
        panel.loc[fixed,col] = panel.loc[fixed,'seed_42']
    if not np.isfinite(panel[COLS]).all().all():
        raise ValueError('Invalid loss')
    panel['fixed'] = fixed
    panel.to_csv('seed_scores.csv',index=False,float_format='%.12g')


def signed_rank(delta):
    """Exact two-sided conditional sign distribution, excluding zero differences."""
    x = np.round(np.asarray(delta),12)
    x = x[x!=0]
    if not len(x):
        return 1.
    ranks = np.rint(2*rankdata(abs(x))).astype(int)
    pos = ranks[x>0].sum()
    tail = min(pos,ranks.sum()-pos)
    counts = np.zeros(tail+1,dtype=np.int64)
    counts[0] = 1
    for rank in ranks:
        if rank<=tail:
            counts[rank:] += counts[:-rank].copy()
    return min(1.,2*int(counts.sum())/2**len(x))


def holm(p):
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return result


@lru_cache(None)
def bootstrap_counts(n):
    draws = np.random.default_rng(42).integers(0,n,(10000,n))
    return np.array([(draws==j).sum(1) for j in range(n)]).T.astype(float)


def compare(panel,reference):
    # Each table receives one vote, regardless of task count or repeat count.
    tables = panel.groupby(['dataset','model'])[COLS].mean()
    losses = tables.mean(axis=1).unstack()
    if losses.isna().any().any():
        raise ValueError('Unpaired model panel')
    by_seed = tables.groupby('model').mean()
    diff = losses.subtract(losses[reference],axis=0)
    n = len(diff)
    if n>=2:
        counts = bootstrap_counts(n)
        intervals = np.quantile(counts @ diff.to_numpy()/n,[.025,.975],axis=0)
    rows = []
    for j,name in enumerate(losses):
        d = diff[name].round(12)
        result = dict(model=name,reference=reference,mean_ood=float(losses[name].mean()),
                      seed_sd=float(by_seed.loc[name].std(ddof=1)),**by_seed.loc[name].to_dict())
        if name!=reference:
            result.update(delta=float(diff[name].mean()),wins=int((d<0).sum()),
                          ties=int((d==0).sum()),losses=int((d>0).sum()))
            if n>=2:
                result.update(low=float(intervals[0,j]),high=float(intervals[1,j]),p=signed_rank(d))
        rows.append(result)
    tested = [r for r in rows if 'p' in r]
    for row,adj in zip(tested,holm([r['p'] for r in tested])):
        row['adjusted'] = float(adj)
    return rows


if __name__=='__main__':
    publish()
