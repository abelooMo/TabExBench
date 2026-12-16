"""Assemble complete-case model comparisons and a portable offline dashboard."""
import json
from pathlib import Path
import pandas as pd
from compare import compare

KEY = ['dataset', 'axis', 'side', 'track']


def combine(base):
    natural = base[base.track == 'natural']
    eligible = natural.loc[natural.n_train + natural.n_test <= 600, 'dataset'].unique()
    subset = base[base.dataset.isin(eligible)].copy()
    parts = [subset]
    metadata = []
    expected = subset[subset.model == 'Forest'].set_index(KEY).sort_index()
    for model, label in [('tabicl', 'TabICLv2'), ('tabpfn', 'TabPFN-v2')]:
        root = Path('runs') / model
        meta = json.loads((root / 'metadata.json').read_text())
        if (meta['package'], meta['estimators'], meta['max_rows']) != (model, 1, 600):
            raise ValueError(meta)
        metadata.append(meta)
        scores = pd.read_csv(root / 'tasks.csv')
        if set(scores.model) != {model}:
            raise ValueError(model)
        cols = ['n_train', 'n_test', 'n_near', 'n_middle', 'n_far', 'n_outside', 'coverage']
        pd.testing.assert_frame_equal(expected[cols], scores.set_index(KEY).sort_index()[cols])
        parts.append(scores.assign(model=label))
    combined = pd.concat(parts, ignore_index=True)
    combined['rank'] = combined.groupby(KEY).ood.rank()
    Path('weights.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return combined


def main():
    base = pd.read_csv('tasks.csv')
    small = combine(base)
    for filename, frame in [('small.csv', small), ('small_paired.csv', compare(small)),
                            ('paired.csv', compare(base))]:
        frame.to_csv(filename, index=False, float_format='%.9g')
    cols = ['dataset','axis','side','track','model','ood','iid','rank','near','middle','far','response','gain','n_test']
    data = [df[cols].to_json(orient='records') for df in (base, small)]
    template = Path('dashboard.html').read_text()
    Path('index.html').write_text(template.replace('/*DATA*/', '[' + ','.join(data) + ']'))


if __name__ == '__main__':
    main()
