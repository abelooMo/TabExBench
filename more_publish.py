"""Verify task coverage for each new model and publish one row per fit/track."""
import pandas as pd
import numpy as np
from core import KEY
from more_models import BOTH, CLASS_ONLY
from difficulty_publish import frozen


def collect(problem):
    cat = problem=='classification'
    kinds = BOTH+(CLASS_ONLY if cat else ())
    old = pd.concat([frozen(problem),pd.read_csv('geometry_scores.csv').query('problem==@problem')])
    keys = KEY+['track']
    expected = old[old.model==('Prior' if cat else 'Mean')].drop_duplicates(keys)
    small = old[old.model=='TabICLv2'].drop_duplicates(keys)
    for kind in kinds:
        frame = pd.read_csv(f'runs/more-{kind}-{problem}.csv')
        reference = expected if kind=='base' else small
        for name,rows in frame.groupby('model'):
            check = rows.merge(reference[keys+['n_train','n_test']],on=keys,how='outer',
                               suffixes=('','_ref'),validate='one_to_one')
            for field in ['n_train','n_test']:
                if not check[field].eq(check[field+'_ref']).all():
                    raise ValueError((problem,name,field))
            if not np.isfinite(rows[['iid','ood']]).all().all():
                raise ValueError((problem,name))
        yield frame.assign(foundation=kind!='base')


if __name__=='__main__':
    df = pd.concat([x for problem in ('regression','classification') for x in collect(problem)])
    assert not df.duplicated(KEY+['model','track']).any()
    print(df.groupby('problem').model.nunique())
    df.to_csv('extra_scores.csv',index=False,float_format='%.12g')
