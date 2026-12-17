"""Verify checkpoint scores and pool only common tasks."""
import json
from pathlib import Path
import pandas as pd
from expanded import KEY


def combine():
    baseline = pd.read_csv('expanded.csv')
    identity = KEY + ['track']
    eligible = baseline.query("model=='Forest' and track=='natural' and n_train+n_test<=600")
    common = baseline.merge(eligible[KEY], on=KEY, validate='many_to_one')
    expected = common[common.model == 'Forest'].set_index(identity).sort_index()
    parts = [common]
    for metadata in json.loads(Path('weights.json').read_text()):
        name = metadata['package']
        root = Path('runs') / ('ext-'+name)
        if metadata != json.loads((root/'metadata.json').read_text()):
            raise ValueError('Unexpected checkpoint metadata for '+name)
        scores = pd.read_csv(root/'tasks.csv')
        columns = ['n_train','n_test','n_near','n_middle','n_far','n_outside','scale_ratio','mean_gap']
        pd.testing.assert_frame_equal(expected[columns], scores.set_index(identity).sort_index()[columns])
        if set(scores.model) != {name}:
            raise ValueError(name)
        parts.append(scores.assign(model={'tabicl':'TabICLv2','tabpfn':'TabPFN-v2'}[name]))
    scores = pd.concat(parts, ignore_index=True)
    scores['rank'] = scores.groupby(identity).ood.rank()
    scores.to_csv('expanded_small.csv', index=False, float_format='%.10g')


if __name__ == '__main__':
    combine()
