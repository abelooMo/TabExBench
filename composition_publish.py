"""Assemble complete, paired panels from the composition runs."""
import pandas as pd
import bench
from composition import KEY


def read(name):
    return pd.read_csv(f'runs/comp-{name}.csv')


def publish(name, frames, size):
    df = pd.concat(frames, ignore_index=True)
    groups = df.groupby(KEY + ['track'])
    if (not groups.size().eq(size).all() or not groups.model.nunique().eq(size).all()
            or df.model.nunique() != size or not groups.n_test.nunique().eq(1).all()
            or df.ood.isna().any()):
        raise ValueError(f'Incomplete panel in {name}')
    df['rank'] = groups.ood.rank()
    df.to_csv(f'composition_{name}.csv', index=False, float_format='%.12g')
    print(name, groups.ngroups, df.dataset.nunique())


if __name__ == '__main__':
    for kind in ('coverage', 'splits'):
        pd.concat([read(f'{p}-{kind}') for p in ('regression','classification')]).to_csv(
            f'composition_{kind}.csv', index=False)
    names = {'tabicl':'TabICLv2', 'tabpfn':'TabPFN-v2'}
    reg = read('regression-scores')
    publish('regression', [reg], 9)
    small = {name for name,x,y,axes in bench.tables() if len(y)<=600}
    extra = [read(m+'/tasks').replace({'model':names}) for m in names]
    publish('small', [reg[reg.dataset.isin(small)], *extra], 11)
    publish('classification', [read('classification-scores'),
                               *[read(m+'-class') for m in names]], 8)
