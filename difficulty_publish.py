"""Check rerun errors against frozen panels before publishing distance bins."""
import pandas as pd
import numpy as np
from difficulty import KEY, LEVELS


def frozen(problem):
    if problem=='classification':
        files = [('class_scores',None),('composition_classification','composition')]
    else:
        files = [('tasks','axis'),('small','axis'),('expanded',None),('expanded_small',None),
                 ('composition_regression','composition'),('composition_small','composition')]
    frames = []
    for name,family in files:
        df = pd.read_csv(name+'.csv').assign(problem=problem)
        if family:
            df['family'] = family
        frames.append(df)
    return pd.concat(frames).drop_duplicates(KEY+['model','track'])


def panel(problem):
    parts = [pd.read_csv(f'runs/levels-{problem}-{kind}.csv') for kind in ('base','tabicl','tabpfn')]
    scores = pd.concat(parts)
    join = KEY+['model','track']
    checked = frozen(problem)[join+['ood','n_test']].merge(scores,on=join,how='outer',validate='one_to_one')
    assert checked.n_test.eq(checked.n_all).all()
    delta = (checked.ood-checked['all']).abs()
    print(problem,delta.groupby(checked.model).max())
    np.testing.assert_allclose(checked.ood,checked['all'],rtol=1e-4,atol=1e-6)
    return checked.reindex(columns=join+['n_all']+[field for k in LEVELS+['undefined'] for field in ('n_'+k,k)])


if __name__=='__main__':
    problems = ['classification','regression']
    scores = pd.concat([panel(p) for p in problems])
    splits = pd.concat([pd.read_csv(f'runs/levels-{p}-rows.csv',float_precision='round_trip') for p in problems])
    print(pd.crosstab(splits.problem,splits.level))
    scores.to_csv('difficulty_scores.csv',index=False,float_format='%.12g')
    splits.to_csv('difficulty_splits.csv',index=False)
