"""Check model coverage before producing classification ranks."""
import numpy as np
import pandas as pd
from classification import KEY, models


def combine():
    keys = KEY + ['track']
    base = pd.read_csv('runs/class-base.csv')
    expected = base[base.model=='Forest'].set_index(keys).sort_index()
    parts = [base]
    for model in ['tabicl','tabpfn']:
        scores = pd.read_csv('runs/'+model+'-class.csv')
        cols = ['n_train','n_test','classes','test_classes']
        pd.testing.assert_frame_equal(expected[cols],scores.set_index(keys).sort_index()[cols])
        parts.append(scores)
    df = pd.concat(parts, ignore_index=True)
    panel = df.pivot(index=keys, columns='model', values='ood')
    if set(panel) != set(models()) | {'TabPFN-v2','TabICLv2'} or not np.isfinite(panel).all().all():
        raise ValueError('Incomplete classification panel')
    df['rank'] = df.groupby(keys).ood.rank()
    df.to_csv('class_scores.csv', index=False, float_format='%.12g')


if __name__ == '__main__':
    combine()
