"""Exploratory paired TabPFN-3 comparisons, independent of leaderboard roster."""
import pandas as pd
from seed_stats import JOIN, COLS, compare, holm

BASE = 'TabPFN-3'
OOD = BASE+' OOD'


def paired(frame):
    rows = frame[frame.model.isin([BASE,OOD])]
    keys = [c for c in JOIN if c!='model']+['n_test']
    wide = rows.pivot(index=keys,columns='model',values=COLS)
    if wide.empty or wide.isna().any().any() or set(rows.model)!={BASE,OOD}:
        raise ValueError('Missing paired TabPFN-3 score')
    panels, details = [], []
    for (problem,track),section in rows.groupby(['problem','track']):
        for family in ['all',*sorted(section.family.unique())]:
            block = section if family=='all' else section[section.family==family]
            tables = block.groupby(['dataset','model'])[COLS].mean().mean(axis=1).unstack()
            meta = dict(problem=problem,track=track,family=family)
            result = next(r for r in compare(block,BASE) if r['model']==OOD)
            panels.append(dict(**meta,datasets=len(tables),tasks=len(block)//2,
                               default=tables[BASE].mean(),ood=tables[OOD].mean(),
                               **{k:result.get(k) for k in ('delta','low','high','wins','ties','losses','p')}))
            counts = block[block.model==BASE].groupby('dataset').size()
            for name,r in tables.iterrows():
                details.append(dict(**meta,dataset=name,tasks=counts[name],default=r[BASE],
                                    ood=r[OOD],delta=r[OOD]-r[BASE]))
    summary = pd.DataFrame(panels)
    valid = summary.p.notna()
    summary.loc[valid,'adjusted'] = holm(summary.loc[valid,'p'].to_numpy())
    return summary,pd.DataFrame(details)


def publish():
    summary,details = paired(pd.read_csv('seed_scores.csv'))
    summary.to_csv('v3_comparison.csv',index=False,float_format='%.12g')
    details.to_csv('v3_datasets.csv',index=False,float_format='%.12g')


    labels = {'regression':'小表回归','classification':'分类'}
    lines = []
    for row in summary.query("family=='axis'").itertuples():
        lines.append(f'<tr><td>{labels[row.problem]}</td><td>{row.track.title()}</td>'
                     f'<td>{row.datasets}</td><td>{row.default:.4f}</td><td>{row.ood:.4f}</td>'
                     f'<td>{row.delta:+.4f}</td><td>[{row.low:+.4f}, {row.high:+.4f}]</td>'
                     f'<td>{row.wins} / {row.ties} / {row.losses}</td><td>{row.adjusted:.3g}</td></tr>')
    return ''.join(lines)


if __name__=='__main__':
    publish()
