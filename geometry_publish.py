"""Freeze v0.13 manifests and aligned panels from local runs."""
import pandas as pd
from core import KEY


def read(problem,kind):
    return pd.read_csv(f'runs/geo-{problem}-{kind}.csv',float_precision='round_trip')


def assemble(problem):
    base = read(problem,'base')
    all_scores = pd.concat([base,read(problem,'tabicl'),read(problem,'tabpfn')])
    if problem=='regression':
        panels = [('full',base,9),('small',all_scores[all_scores.n_rows<=600],11)]
    else:
        panels = [('classification',all_scores,8)]
    for scope,panel,n in panels:
        groups = panel.groupby(KEY+['track'])
        if (not groups.size().eq(n).all() or not groups.model.nunique().eq(n).all()
                or panel.model.nunique()!=n or panel.ood.isna().any()
                or not groups.n_test.nunique().eq(1).all()):
            raise ValueError(scope)
        yield panel.assign(scope=scope,rank=groups.ood.rank())


if __name__=='__main__':
    problems = ['regression','classification']
    for kind in ('audit','splits','coverage'):
        df = pd.concat([read(p,kind) for p in problems])
        df.to_csv('geometry_'+kind+'.csv',index=False)
    results = pd.concat([panel for p in problems for panel in assemble(p)])
    results.to_csv('geometry_scores.csv',index=False,float_format='%.12g')
