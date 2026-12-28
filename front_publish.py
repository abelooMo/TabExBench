"""Validate complete paired panels before rebuilding the leaderboard."""
import numpy as np
import pandas as pd
from core import KEY
from frontiers import KINDS
from seed_stats import COLS, compare, bootstrap_counts, signed_rank, holm
from elo import rate

PANEL = KEY+['track']


def validate(frame, manifest):
    splits = manifest.set_index(KEY)
    expected = splits.train.str.split().str.len().rename('n_train').to_frame()
    parts = []
    for track, field in [('natural','test'),('matched','matched')]:
        counts = expected.assign(track=track,n_test=splits[field].str.split().str.len())
        parts.append(counts[counts.n_test>=10])
    expected = pd.concat(parts).set_index('track',append=True).sort_index()
    if not np.isfinite(frame[['iid']+COLS]).all().all():
        raise ValueError('Incomplete losses')
    for problem, block in frame.groupby('problem'):
        if block.model.nunique()!=len(KINDS):
            raise ValueError('Missing models')
        for _, rows in block.groupby('model'):
            actual = rows.set_index(PANEL)[['n_train','n_test']].sort_index()
            pd.testing.assert_frame_equal(actual,expected.loc[[problem]].astype(int))
    if set(frame.problem)!=set(manifest.problem):
        raise ValueError('Missing problem')


def publish():
    rows = pd.concat([pd.read_csv(f'runs/front-{kind}-{problem}.csv')
                      for kind in KINDS for problem in ('regression','classification')],ignore_index=True)
    rows['seed_42'] = rows.ood
    manifest = pd.read_csv('front_splits.csv')
    validate(rows,manifest)
    rows['rank'] = rows.groupby(PANEL).ood.rank()
    rows.to_csv('front_scores.csv',index=False)
    # Keep the denominator fixed across the five training boundaries.
    paired = rows.merge(manifest[KEY+['train_std']],on=KEY,validate='many_to_one')
    keys = ['problem','track','dataset','axis','side','model']
    paired['loss'] = paired[COLS].mean(axis=1)*paired.train_std.fillna(1)
    result = []
    for before,after in [('progress50',f'progress{i}') for i in (60,70,80,90)]+[('radial','explicit')]:
        left,right = [paired[paired.family==f].set_index(keys).sort_index() for f in (before,after)]
        pd.testing.assert_index_equal(left.index,right.index)
        scale = left.train_std.fillna(1)
        delta = pd.DataFrame(dict(baseline=left.loss/scale,alternative=right.loss/scale))
        delta['change'] = delta.alternative-delta.baseline
        result.append(delta.groupby(['problem','track','dataset','model']).mean().assign(start=before,end=after))
    pairs = pd.concat(result).reset_index()
    pairs.to_csv('front_pairs.csv',index=False)
    comparisons = []
    fields = ['problem','track','start','end','model']
    for key, block in pairs.groupby(fields):
        change = block.sort_values('dataset').change.to_numpy()
        n = len(change)
        low,high = np.quantile(bootstrap_counts(n) @ change/n,[.025,.975])
        comparisons.append(dict(zip(fields,key),datasets=n,change=change.mean(),
                                low=low,high=high,p=signed_rank(change)))
    tests = pd.DataFrame(comparisons)
    tests['adjusted'] = holm(tests.p.to_numpy())
    tests.to_csv('front_comparisons.csv',index=False)


def boards():
    from metrics import leaderboard, CORE, LEVELS
    from classification import METRICS
    frame = pd.read_csv('front_scores.csv')
    validate(frame,pd.read_csv('front_splits.csv'))
    output, summary = {}, []
    for scope, mask in [('small',frame.problem=='regression'),('classification',frame.problem=='classification'),
                        ('binary',frame.classes==2),('multiclass',frame.classes>2)]:
        output[scope] = {}
        fields = (CORE if scope=='small' else METRICS)+LEVELS
        for (family,track), group in frame[mask].groupby(['family','track']):
            board = leaderboard(group,fields)
            tasks = group.drop_duplicates(KEY)
            board['counts'] = {k:int(tasks['n_'+k].sum()) for k in LEVELS+['undefined']}
            board['stats'] = compare(group,'Ridge' if scope=='small' else 'Logistic')
            board['elo'] = rate(group)
            output[scope][family+track] = board
            for row,stats,elo in zip(board['rows'],board['stats'],board['elo']['rows']):
                assert row['model']==stats['model']==elo['model']
                summary.append(dict(scope=scope,family=family,track=track,tasks=board['tasks'],
                       datasets=board['datasets'],elo=elo['elo'],**stats,**{k:row[k][0] for k in fields}))
    pd.DataFrame(summary).to_csv('front_summary.csv',index=False)
    return output


if __name__=='__main__':
    publish()
    boards()
