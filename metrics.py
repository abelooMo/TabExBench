"""Dataset-weighted summaries and influence checks from frozen results."""
from pathlib import Path
import json
import re
from latex2mathml.converter import convert
from html import escape
from itertools import combinations
import numpy as np
import pandas as pd

KEY = ['dataset', 'axis', 'side', 'track']


def enrich(scores, desc):
    df = scores.merge(desc, on=KEY, validate='many_to_one', how='left')
    if not df.queries.eq(df.n_test).all():
        raise ValueError('Diagnostic and scored query sets disagree')
    df['degradation'] = df.ood * df.scale_ratio / df.iid.replace(0, np.nan)
    df['far_delta'] = df.far - df.near
    return df


def strata(df):
    for dimension in ['all', 'side', 'proxy', 'distance_group', 'shift']:
        groups = [('all', df)] if dimension == 'all' else df.groupby(dimension)
        for group, part in groups:
            yield dimension, group, part


def summaries(df):
    for dimension, group, part in strata(df):
        for model, scores in part.groupby('model'):
            a = scores.groupby('dataset').mean(numeric_only=True)
            yield dict(dimension=dimension, group=group, model=model,
                       datasets=len(a), tasks=len(scores), mean=a.ood.mean(),
                       median=a.ood.median(), p90=a.ood.quantile(.9),
                       rank=a['rank'].mean(), gain=a.gain.mean(),
                       response=a.response.mean(), iid=a.iid.mean(),
                       median_degradation=a.degradation.median(),
                       far_minus_near=a.far_delta.mean(), band_tables=a.far_delta.count(),
                       outside=a.outside.mean(), outside_tables=a.outside.count())


def comparisons(a):
    indices = np.random.default_rng(42).integers(len(a), size=(10000, len(a)))
    for first, second in combinations(a.columns, 2):
        delta = (a[first] - a[second]).to_numpy()
        lo, hi = np.quantile(delta[indices].mean(1), [.025, .975])
        wins, ties = (delta < 0).sum(), (delta == 0).sum()
        yield dict(first=first, second=second, wins=wins, ties=ties,
                   losses=len(a)-wins-ties, win_rate=wins/len(a),
                   mean_delta=delta.mean(), low=lo, high=hi)


def influence(a):
    for name in a.index:
        remaining = a.drop(index=name).mean()
        for model, value in remaining.items():
            yield dict(removed=name, model=model, mean_without=value,
                       change=value-a[model].mean(), rank_without=remaining.rank()[model])


LEVELS = ['mild','moderate','hard','extreme']
CORE = ['iid','ood','degradation','near','middle','far','gain','outside','rank']


def leaderboard(rows, metrics=CORE):
    """Resample identical table indices for each model within each metric."""
    grouped = rows.groupby(['dataset', 'model'])[metrics].mean()
    results = {m: {'model': m} for m in sorted(rows.model.unique())}
    for metric in metrics:
        panel = grouped[metric].unstack().dropna()
        n = len(panel)
        if not n and metric in LEVELS+['outside','auc','gain','near','middle','far']:
            for row in results.values():
                row[metric] = [None,None,None,0]
            continue
        if not n:
            raise ValueError(f'No common dataset for {metric}')
        draws = np.random.default_rng(42).integers(n, size=(10000, n))
        for model, values in panel.items():
            samples = values.to_numpy()[draws].mean(axis=1)
            low, high = np.quantile(samples, [.025, .975])
            results[model][metric] = [values.mean(), low, high, n]
    return dict(datasets=rows.dataset.nunique(), tasks=len(rows.drop_duplicates(KEY)),
                rows=list(results.values()))


def render_math(text):
    """Compile TeX before inserting dataset names or audit values."""
    numbers = iter(range(1, 1000))

    def formula(match):
        block, inline = match.groups()
        if inline:
            return convert(inline, display='inline')
        number = next(numbers)
        math = convert(block, display='block')
        tex = escape(block).replace('\\', '&#92;')
        return (f'<div class="expression" id="eq-{number}">'
                f'<div class="notation">{math}</div>'
                f'<button type="button" data-tex="{tex}" title="复制 LaTeX" '
                f'aria-label="复制公式 {number} 的 LaTeX">({number})</button></div>')

    return re.sub(r'\\\[(.+?)\\\]|\\\((.+?)\\\)', formula, text)


def protocol(audit):
    from bench import TABLES, EXTRA
    from uci import SPECS
    registry = TABLES | EXTRA | {
        'UCI/' + slug.replace('+', '_'): (target, axes, extra, cats)
        for _, slug, target, axes, extra, cats in SPECS}
    choices, cards = [], []
    for name, rows in audit.groupby('dataset', sort=False):
        target, axes, extra, cats = map(escape, registry[name])
        choices.append(f'<option>{escape(name)}</option>')
        card = [f'<p>预测目标 <strong>{target}</strong>　候选轴 {axes}<br>'
                f'其他数值列 {extra or "无"}　独热编码列 {cats or "无"}</p>']
        for row in rows.itertuples():
            direction = '高端 ＞' if row.side == 'high' else '低端 ＜'
            status = ['均未达标','一个支持','一致支持'][row.support]
            card.append(f'<div class="task"><strong>{escape(row.axis)} · {direction} {row.boundary:g}　{status}</strong>'
                        f'<br>训练 {row.n_train} 行 · 自然测试 {row.n_test} 行 · 匹配 {row.matched} 行'
                        + ('（不足 10 行）' if row.matched < 10 else '') +
                        f'<br>Ridge　P {row.ridge_skill:.2%}　I {row.ridge_importance:.2%}'
                        f'<br>随机森林　P {row.forest_skill:.2%}　I {row.forest_importance:.2%}</div>')
        cards.append(''.join(card))
    counts = audit.support.value_counts()
    summary = f'一致支持 {counts[2]} · 一个支持 {counts[1]} · 均未达标 {counts[0]}'
    text = Path('protocol.html').read_text().replace('<!--COUNTS-->', summary)
    from v3_pairs import publish
    text = text.replace('<!--V3PAIRS-->',publish())
    return render_math(text).replace('<!--OPTIONS-->', ''.join(choices)), cards


def main():
    desc = pd.read_csv('diagnostics.csv')
    audit = pd.read_csv('audit.csv')
    axes = KEY[:3]
    text, cards = protocol(audit)
    selected = pd.read_csv('core_audit.csv').query("decision == 'core'")
    core_summary = []

    graded = pd.read_csv('difficulty_scores.csv')
    join = KEY+['model']
    lookup = {key:part[join+LEVELS+['n_'+k for k in LEVELS+['undefined']]]
              for key,part in graded.groupby(['problem','family'])}

    extra = pd.read_csv('extra_scores.csv')
    additions = {key:part for key,part in extra.groupby(['problem','family'])}
    from seed_stats import compare, COLS
    repeats = {key:part[join+COLS] for key,part in
               pd.read_csv('seed_scores.csv').groupby(['problem','family'])}
    from elo import rate
    ratings, matches = [], []
    inference = []
    extended_summary = []

    def extend(board, rows, family, fields):
        problem = 'classification' if 'accuracy' in fields else 'regression'
        extra_rows = additions[problem,family]
        if problem=='regression' and 'TabICLv2' not in set(rows.model):
            extra_rows = extra_rows[~extra_rows.foundation]
        extra_rows = extra_rows.merge(rows[KEY].drop_duplicates(),on=KEY,validate='many_to_one')
        combined = pd.concat([rows[KEY+['model']+fields],
                              extra_rows[KEY+['model']+[k for k in fields if k!='rank']]])
        groups = combined.groupby(KEY)
        if not groups.model.nunique().eq(combined.model.nunique()).all():
            raise ValueError('Incomplete extended panel')
        combined['rank'] = groups.ood.rank()
        board['extended'] = leaderboard(combined,fields)['rows']
        panel = combined[join+['ood']].merge(repeats[problem,family],on=join,how='left',
                                             validate='one_to_one')
        np.testing.assert_allclose(panel.ood,panel.seed_42,rtol=1e-6,atol=1e-8)
        reference = 'Ridge' if problem=='regression' else 'Logistic'
        board['elo'] = rate(panel)
        board['original_elo'] = rate(panel[panel.model.isin(rows.model.unique())])
        board['stats'] = compare(panel,reference)
        board['original_stats'] = compare(panel[panel.model.isin(rows.model.unique())],reference)

    def graded_board(rows, family, metrics=CORE):
        problem = 'regression' if metrics==CORE else 'classification'
        panel = rows.merge(lookup[problem,family],on=join,how='left',validate='one_to_one')
        if panel.n_mild.isna().any():
            raise ValueError('Missing difficulty scores')
        board = leaderboard(panel, metrics+LEVELS)
        extend(board,panel,family,metrics+LEVELS)
        unique = panel.drop_duplicates(KEY)
        board['counts'] = {k:int(unique['n_'+k].sum()) for k in LEVELS+['undefined']}
        return board

    def add_core(scope, family, track, rows, metrics=CORE):
        problem = 'regression' if scope in ('full','small') else 'classification'
        keep = selected[(selected.problem==problem)&(selected.family==family)]
        panel = rows.merge(keep[axes], on=axes, validate='many_to_one')
        if panel.empty:
            return
        board = graded_board(panel, family, metrics)
        data[scope]['core'+family+track] = board
        for row in board['rows']:
            core_summary.append(dict(scope=scope,family=family,track=track,
                                     datasets=board['datasets'],tasks=board['tasks'],
                                     model=row['model'],**{k:row[k][0] for k in metrics}))

    reports = {'metrics': [], 'head_to_head': [], 'influence': []}
    data = {}
    for scope, file in [('full','tasks.csv'), ('small','small.csv')]:
        df = enrich(pd.read_csv(file), desc)
        df = df.merge(audit[axes+['support']], on=axes, how='left', validate='many_to_one')
        if df.support.isna().any():
            raise ValueError('Unaudited task')
        data[scope] = {}
        for track, rows in df.groupby('track'):
            add_core(scope,'axis',track,rows)
            data[scope][track] = graded_board(rows, "axis")
            for level in (1, 2):
                data[scope][track+str(level)] = graded_board(rows[rows.support >= level], "axis")
            reports['metrics'].extend(dict(scope=scope, track=track, **r) for r in summaries(rows))
            for dimension, group, part in strata(rows):
                scores = part.pivot(index=KEY, columns='model', values='ood')
                if not np.isfinite(scores.to_numpy()).all():
                    raise ValueError('Incomplete model panel')
                a = scores.groupby(level='dataset').mean()
                for key, records in [('head_to_head', comparisons(a)), ('influence', influence(a))]:
                    reports[key].extend(dict(scope=scope, track=track, dimension=dimension,
                                             group=group, **r) for r in records)
    for key, report in reports.items():
        pd.DataFrame(report).to_csv(key+'.csv', index=False, float_format='%.10g')
    expanded_audit = pd.read_csv('expanded_audit.csv')
    summaries_new = []
    for scope, file in [('full', 'expanded.csv'), ('small', 'expanded_small.csv')]:
        df = pd.read_csv(file)
        df['degradation'] = df.ood * df.scale_ratio / df.iid.replace(0, np.nan)
        df = df.merge(expanded_audit[['family', *axes, 'support']],
                      on=['family', *axes], how='left', validate='many_to_one')
        if df.support.isna().any():
            raise ValueError('Missing expansion audit')
        for (family, track), rows in df.groupby(['family', 'track']):
            add_core(scope,family,track,rows)
            for level in (0, 1, 2):
                panel = rows[rows.support >= level]
                board = graded_board(panel, family)
                data[scope][family + track + (str(level) if level else '')] = board
                for row in board['rows']:
                    summaries_new.append(dict(scope=scope, family=family, track=track,
                                              support_min=level, model=row['model'],
                                              datasets=board['datasets'], tasks=board['tasks'],
                                              **{k:row[k][0] for k in CORE}))
    pd.DataFrame(summaries_new).to_csv('expanded_summary.csv', index=False, float_format='%.10g')
    from classification import METRICS
    cls = pd.read_csv('class_scores.csv')
    class_summary = []
    for scope, subset in [('classification',cls),('binary',cls[cls.classes==2]),
                          ('multiclass',cls[cls.classes>2])]:
        data[scope] = {}
        for (family, track), rows in subset.groupby(['family','track']):
            add_core(scope,family,track,rows,METRICS)
            board = graded_board(rows, family, METRICS)
            data[scope][family+track] = board
            for row in board['rows']:
                class_summary.append(dict(scope=scope,family=family,track=track,
                                          datasets=board['datasets'],tasks=board['tasks'],
                                          model=row['model'],**{k:row[k][0] for k in METRICS}))
    pd.DataFrame(class_summary).to_csv('class_summary.csv', index=False, float_format='%.10g')
    combined = []
    cls = pd.read_csv('composition_classification.csv')
    for scope, subset in [('full', pd.read_csv('composition_regression.csv')),
                          ('small', pd.read_csv('composition_small.csv')),
                          ('classification', cls), ('binary', cls[cls.classes==2]),
                          ('multiclass', cls[cls.classes>2])]:
        metrics = METRICS
        if scope in ('full', 'small'):
            metrics = CORE
            subset['degradation'] = subset.ood * subset.scale_ratio / subset.iid.replace(0, np.nan)
        for track, rows in subset.groupby('track'):
            board = graded_board(rows, "composition", metrics)
            add_core(scope,'composition',track,rows,metrics)
            data[scope]['composition'+track] = board
            for row in board['rows']:
                combined.append(dict(scope=scope, track=track, datasets=board['datasets'],
                                     tasks=board['tasks'], model=row['model'],
                                     **{k:row[k][0] for k in metrics}))
    pd.DataFrame(combined).to_csv('composition_summary.csv', index=False, float_format='%.10g')
    pd.DataFrame(core_summary).to_csv('core_summary.csv',index=False,float_format='%.10g')
    geo = pd.read_csv('geometry_scores.csv')
    audit_geo = pd.read_csv('geometry_audit.csv')
    geo = geo.merge(audit_geo[['problem','family',*axes,'decision']],
                    on=['problem','family',*axes],validate='many_to_one')
    records = []
    for (scope,family,track), rows in geo.groupby(['scope','family','track']):
        panels = [(scope,rows)]
        if scope=='classification':
            panels.extend([('binary',rows[rows.classes==2]),('multiclass',rows[rows.classes>2])])
        for name,panel in panels:
            fields = (CORE if scope!='classification' else METRICS)+LEVELS
            for prefix,part in [('',panel),('core',panel[panel.decision=='core'])]:
                if part.empty:
                    continue
                board = leaderboard(part,fields)
                extend(board,part,family,fields)
                tasks = part.drop_duplicates(KEY)
                board['counts'] = {k:int(tasks['n_'+k].sum()) for k in LEVELS+['undefined']}
                data[name][prefix+family+track] = board
                for r in board['rows']:
                    records.append(dict(scope=name,family=family,track=track,subset=prefix or 'all',
                                        tasks=board['tasks'],datasets=board['datasets'],model=r['model'],
                                        **{k:r[k][0] for k in fields}))
    pd.DataFrame(records).to_csv('geometry_summary.csv',index=False,float_format='%.10g')
    for scope, panels in data.items():
        for selection, board in panels.items():
            for roster,field in [('extended','stats'),('original','original_stats')]:
                scores = board['elo' if roster=='extended' else 'original_elo']
                meta = dict(scope=scope,selection=selection,roster=roster)
                ratings.extend(dict(**meta,datasets=board['datasets'],tasks=board['tasks'],**r)
                               for r in scores['rows'])
                for name,details in scores['tables'].items():
                    for r,(ood,w,t,l) in zip(scores['rows'],details):
                        matches.append(dict(**meta,dataset=name,model=r['model'],ood=ood,
                                            wins=w,ties=t,losses=l))
                inference.extend(dict(scope=scope,selection=selection,roster=roster,
                                      datasets=board['datasets'],tasks=board['tasks'],**r)
                                 for r in board[field])
            for row in board['extended']:
                extended_summary.append(dict(scope=scope,selection=selection,datasets=board['datasets'],
                    tasks=board['tasks'],model=row['model'],**{k:v[0] for k,v in row.items() if k!='model'}))
    pd.DataFrame(extended_summary).to_csv('extended_summary.csv',index=False,float_format='%.10g')
    pd.DataFrame(inference).to_csv('seed_summary.csv',index=False,float_format='%.12g')
    pd.DataFrame(ratings).to_csv('elo_summary.csv',index=False,float_format='%.12g')
    pd.DataFrame(matches).to_csv('elo_datasets.csv',index=False,float_format='%.15g')
    from front_publish import boards
    template = Path('dashboard.html').read_text().replace('/*FRONT*/',json.dumps(boards(),allow_nan=False))
    guide = Path('guide_template.html').read_text()
    guide = guide.replace('<!--PROTOCOL-->', text).replace('/*CARDS*/', json.dumps(cards, ensure_ascii=False))
    Path('guide.html').write_text(guide)
    Path('index.html').write_text(template.replace('/*DATA*/', json.dumps(data, allow_nan=False)))


if __name__ == '__main__':
    main()
