import unittest
from bench import tables, split, match, np, pd


class Protocol(unittest.TestCase):
    def test_manifest(self):
        saved = pd.read_csv('splits.csv')
        scores = pd.read_csv('tasks.csv')
        matched = scores[scores.track == 'matched'].set_index(['dataset','axis','side']).index.unique()
        count = 0
        for name, x, y, axes in tables():
            for j, axis in enumerate(axes):
                for sign, side in [(1, 'high'), (-1, 'low')]:
                    v = x[:, j]*sign
                    tr, te, edge, bands = split(v)
                    self.assertLess(v[tr].max(), v[te].min())
                    task = saved.query('dataset == @name and axis == @axis and side == @side')
                    np.testing.assert_array_equal(te, task.row)
                    np.testing.assert_array_equal(bands, task.band)
                    nn, gap = match(x[tr], x[te], j)
                    np.testing.assert_array_equal(tr[nn], task.neighbor)
                    np.testing.assert_allclose(gap, task.gap)
                    self.assertEqual((name, axis, side) in matched, sum(gap <= .5) >= 10)
                    np.testing.assert_array_equal(task.iid_test_row, np.random.default_rng(42).permutation(len(y))[len(tr):])
                    count += 1
        self.assertEqual(count, 164)

    def test_results(self):
        df = pd.read_csv('tasks.csv')
        self.assertEqual(len(df), 2754)
        self.assertEqual(df.dataset.nunique(), 50)
        self.assertEqual(df.groupby('track').size().to_dict(), {'matched': 1278, "natural": 1476})
        self.assertTrue((df[df.track == "matched"].n_test >= 10).all())
        self.assertTrue(np.isfinite(df[['iid', 'ood']]).all().all())
        self.assertTrue((df.n_near + df.n_middle + df.n_far == df.n_test).all())
        self.assertTrue((df[df.model.isin(['Mean','Tree','Forest'])].response == 0).all())

    def test_paired_comparison(self):
        from compare import compare
        from bench import models
        df = pd.read_csv('tasks.csv')
        self.assertEqual(set(models()), set(df.model))
        expected = compare(df)
        pd.testing.assert_frame_equal(expected, pd.read_csv('paired.csv'))
        self.assertEqual(expected.groupby('track').datasets.first().to_dict(), {'natural': 50, 'matched': 44})
        with self.assertRaises(ValueError):
            compare(df.iloc[1:])

    def test_single_model(self):
        from bench import evaluate, DummyRegressor
        args = ('toy', np.arange(60).reshape(30, 2).astype(float),
                np.arange(30), 0, 'axis', 1, [])
        rows = list(evaluate(*args, factory=lambda: {'custom': DummyRegressor()}))
        self.assertEqual(rows[0]['model'], 'custom')
        self.assertEqual(rows[0]['gain'], 0)

    def test_foundation_models(self):
        from compare import compare
        scores = pd.read_csv('small.csv')
        self.assertTrue(np.isfinite(scores[['ood','iid']]).all().all())
        self.assertEqual(scores.groupby('track').dataset.nunique().to_dict(),
                         {'natural': 42, 'matched': 36})
        self.assertEqual(set(scores.model) - set(pd.read_csv('tasks.csv').model),
                         {'TabPFN-v2','TabICLv2'})
        keys = ['dataset','axis','side','track']
        groups = scores.groupby(keys)
        self.assertTrue((groups.model.nunique() == 11).all())
        self.assertTrue((groups.n_test.nunique() == 1).all())
        np.testing.assert_allclose(groups.ood.rank(), scores['rank'])
        pd.testing.assert_frame_equal(compare(scores), pd.read_csv('small_paired.csv'))

    def test_diagnostic_groups(self):
        from metrics import enrich, KEY
        desc = pd.read_csv('diagnostics.csv')
        self.assertEqual(len(desc), 306)
        self.assertFalse(desc.duplicated(KEY).any())
        self.assertTrue(desc.multi_fraction.between(0, 1).all())
        df = enrich(pd.read_csv('tasks.csv'), desc)
        np.testing.assert_allclose(df.n_outside / df.n_test, df.outside_fraction)
        for _, rows in df.groupby(KEY[:3]):
            self.assertEqual(rows.ridge_cv.nunique(), 1)
            self.assertEqual(rows.forest_cv.nunique(), 1)

    def test_robustness(self):
        df = pd.read_csv('small.csv').query("track == 'natural'")
        a = df.groupby(['dataset','model']).ood.mean().unstack()
        query = "scope == 'small' and track == 'natural' and dimension == 'all'"
        metrics = pd.read_csv('metrics.csv').query(query).set_index('model')
        np.testing.assert_allclose(metrics.loc[a.columns,'median'], a.median())
        np.testing.assert_allclose(metrics.loc[a.columns,'p90'], a.quantile(.9))
        pairs = pd.read_csv('head_to_head.csv').query(query)
        self.assertEqual(len(pairs), 55)
        for p in pairs.itertuples():
            self.assertEqual(p.wins, sum(a[p.first] < a[p.second]))
            self.assertEqual(p.wins+p.ties+p.losses, len(a))
        influence = pd.read_csv('influence.csv').query(query)
        for name, part in influence.groupby('removed'):
            np.testing.assert_allclose(part.set_index('model').loc[a.columns,'mean_without'],
                                       a.drop(index=name).mean())

    def test_leaderboard(self):
        import json
        from pathlib import Path
        from metrics import CORE, enrich
        html = Path('index.html').read_text()
        self.assertEqual(html.count('<table '), 1)
        data = json.loads(html.split('const data=')[1].split(';')[0])
        for scope, file in [('small', 'small.csv'), ('full', 'tasks.csv')]:
            df = enrich(pd.read_csv(file), pd.read_csv('diagnostics.csv'))
            for track, part in df.groupby('track'):
                board = data[scope][track]
                self.assertEqual(board['datasets'], part.dataset.nunique())
                self.assertEqual(len(board['rows']), part.model.nunique())
                for row in board['rows']:
                    a = part[part.model == row['model']].groupby('dataset')[CORE].mean()
                    for metric in CORE:
                        point, low, high, n = row[metric]
                        self.assertAlmostEqual(point, a[metric].mean())
                        self.assertEqual(n, a[metric].count())
                        self.assertLessEqual(low, high)

    def test_audit(self):
        from audit import KEY
        audit = pd.read_csv('audit.csv').set_index(KEY)
        self.assertEqual(len(audit), 164)
        self.assertTrue(audit.index.is_unique)
        old = pd.read_csv('diagnostics.csv').query("track=='natural'").set_index(KEY)
        hits = np.zeros(len(audit), dtype=int)
        for model in ['ridge', 'forest']:
            full = audit[model+'_full']
            skill, importance = audit[model+'_skill'], audit[model+'_importance']
            np.testing.assert_allclose(skill, 1-full/audit.null_rmse)
            np.testing.assert_allclose(importance, 1-full/audit[model+'_reduced'])
            hits += ((skill >= .05) & (importance >= .05)).astype(int).to_numpy()
        np.testing.assert_array_equal(hits, audit.support)
        for name, x, y, axes in tables():
            for j, axis in enumerate(axes):
                for sign, side in [(1, 'high'), (-1, 'low')]:
                    key = (name, axis, side)
                    row = audit.loc[key]
                    tr, te, edge, _ = split(sign*x[:, j])
                    self.assertEqual((row.n_train, row.n_test), (len(tr), len(te)))
                    self.assertAlmostEqual(row.boundary, sign*edge)
                    for model in ['ridge', 'forest']:
                        self.assertAlmostEqual(row[model+'_full']/y[tr].std(),
                                               old.loc[key, model+'_cv'])

    def test_audited_boards(self):
        import json
        from pathlib import Path
        from audit import KEY
        html = Path('index.html').read_text()
        data = json.loads(html.split('const data=')[1].split(';')[0])
        self.assertNotIn('<article', html)
        self.assertIn('href="guide.html"', html)
        html = Path('guide.html').read_text()
        self.assertIn('href="index.html"', html)
        self.assertNotIn('const data=', html)
        self.assertEqual(html.count('<details'), 16)
        self.assertEqual(html.count('class=\\"task\\"'), 164)
        audit = pd.read_csv('audit.csv')
        for scope, file in [('full', 'tasks.csv'), ('small', 'small.csv')]:
            df = pd.read_csv(file).merge(audit[KEY+['support']], on=KEY)
            for level in [1, 2]:
                for track, rows in df[df.support >= level].groupby('track'):
                    board = data[scope][track+str(level)]
                    self.assertEqual(board['tasks'], len(rows.drop_duplicates(KEY)))
                    a = rows.groupby(['dataset','model']).ood.mean().unstack()
                    self.assertEqual(board['datasets'], len(a))
                    for r in board['rows']:
                        self.assertAlmostEqual(a[r['model']].mean(), r['ood'][0])
                        self.assertEqual(r['ood'][3], len(a))

    def test_math_markup(self):
        import re
        from pathlib import Path
        from xml.etree import ElementTree
        article = Path('guide.html').read_text().split('<article')[1].split('</article>')[0]
        self.assertNotIn('\\', article)
        self.assertEqual(article.count('display="block"'), 69)
        expressions = re.findall(r'<math .*?</math>', article, re.S)
        self.assertEqual(len(expressions), article.count('<math '))
        for expr in expressions:
            root = ElementTree.fromstring(expr)
            self.assertFalse(any(n.tag.endswith('merror') for n in root.iter()))
        for element in ['mfrac', 'msqrt', 'mtable', 'munderover']:
            self.assertIn('<'+element, article)

    def test_copyable_formulas(self):
        import re
        from html import unescape
        from pathlib import Path
        source = Path('protocol.html').read_text()
        page = Path('guide.html').read_text()
        expected = re.findall(r'\\\[(.*?)\\\]', source)
        actual = [unescape(t) for t in re.findall(r'data-tex="([^"]+)"', page)]
        self.assertEqual(actual, expected)
        self.assertEqual(re.findall(r'id="eq-(\d+)"', page),
                         [str(i+1) for i in range(len(expected))])

    def test_extended_splits(self):
        from expanded import geometry, KEY
        manifest = pd.read_csv('expanded_splits.csv').groupby(KEY)
        self.assertEqual(len(manifest), 209)
        for name, x, y, axes in tables():
            for family, axis, side, v, tr, te, clipped, coords, j in geometry(x, axes):
                part = manifest.get_group((family, name, axis, side))
                np.testing.assert_array_equal(part.row, te)
                np.testing.assert_array_equal(np.sort(np.r_[tr, te]), np.arange(len(x)))
                np.testing.assert_array_equal(part.iid_test_row,
                    np.random.default_rng(42).permutation(len(x))[len(tr):])
                np.testing.assert_allclose(part.coordinate, v[te], atol=1e-12)
                self.assertTrue(np.all((v[te]<v[tr].min()) | (v[te]>v[tr].max())))
                self.assertTrue(set(part.band) <= {'near','middle','far'})
                if family == 'central':
                    self.assertEqual(set(part['tail']), {'high','low'})
                    np.testing.assert_allclose(clipped[:,j], part.boundary)
                    np.testing.assert_array_equal(np.delete(clipped,j,1), np.delete(x[te],j,1))
                else:
                    a = 1 if axis == '+'.join(axes) else -1
                    z = (clipped[:,:2]-x[:,:2].mean(0))/x[:,:2].std(0)
                    np.testing.assert_allclose((z[:,0]+a*z[:,1])/np.sqrt(2), part.boundary, atol=1e-12)
                    np.testing.assert_allclose((z[:,1]-a*z[:,0])/np.sqrt(2), coords[te,1], atol=1e-12)
                    np.testing.assert_array_equal(clipped[:,2:], x[te,2:])

    def test_extended_scores(self):
        from expanded import KEY
        audit = pd.read_csv('expanded_audit.csv')
        self.assertEqual(len(audit.drop_duplicates(KEY)), 209)
        for file, n, expected in [('expanded.csv',9,[70,81,119,128]),
                                  ('expanded_small.csv',11,[54,65,87,96])]:
            df = pd.read_csv(file)
            groups = df.groupby(KEY+['track'])
            self.assertTrue((groups.model.nunique()==n).all())
            self.assertTrue((groups.size()==n).all())
            self.assertTrue(np.isfinite(df[['ood','iid','gain']]).all().all())
            self.assertTrue((df.n_test==df.n_near+df.n_middle+df.n_far).all())
            self.assertEqual((df.groupby(['family','track']).size()/n).tolist(), expected)
            np.testing.assert_allclose(groups.ood.rank(), df['rank'])

    def test_classification_coverage(self):
        from classification import KEY, tables, plans
        manifest = pd.read_csv('class_splits.csv').groupby(KEY)
        audit = pd.read_csv('class_coverage.csv').set_index(KEY)
        self.assertEqual((len(audit),len(manifest)), (113,110))
        for name,x,y,axes in tables():
            for family,axis,side,v,tr,te,*_ in plans(x,axes):
                key = (family,name,axis,side)
                supported = np.bincount(y[tr],minlength=max(y)+1).min()>=2
                self.assertEqual(audit.loc[key,'eligible'],supported)
                if supported:
                    part = manifest.get_group(key)
                    np.testing.assert_array_equal(part.row, te)
                    self.assertTrue(((v[te]<v[tr].min()) | (v[te]>v[tr].max())).all())
                    iid = np.setdiff1d(np.arange(len(y)),part.iid_test_row)
                    self.assertEqual(len(iid),len(tr))
                    self.assertEqual(set(y[iid]),set(y))
                    self.assertEqual(set(y[tr]),set(y))

    def test_classification_metrics(self):
        from classification import KEY, scores
        known = scores(np.array([0,1,2]),np.eye(3))
        self.assertEqual(known['ood'],0)
        for key in ('accuracy','balanced','auc','f1'):
            self.assertEqual(known[key],1)
        df = pd.read_csv('class_scores.csv')
        panels = df.groupby(KEY+['track'])
        self.assertEqual(len(panels),215)
        self.assertTrue((panels.model.nunique()==8).all())
        self.assertTrue((panels.size()==8).all())
        self.assertTrue((df.auc.isna()==(df.test_classes==1)).all())
        self.assertTrue((df.ood>=0).all())
        for key in ('accuracy','balanced','auc','f1'):
            self.assertTrue(df[key].dropna().between(0,1).all())
        np.testing.assert_allclose(panels.ood.rank(),df['rank'])

    def test_composition(self):
        import classification
        from composition import cells, diagnostic, KEY
        coverage = pd.read_csv('composition_coverage.csv')
        manifest = pd.read_csv('composition_splits.csv').groupby(KEY)
        self.assertEqual(len(manifest), 144)
        for problem, source, count in [('classification',classification,41), ('regression',__import__('bench'),103)]:
            eligible = coverage[(coverage.problem==problem)&(coverage.status=='eligible')].set_index(KEY)
            self.assertEqual(len(eligible),count)
            checked = 0
            for name,x,y,axes in source.tables():
                if len(axes)!=2:
                    continue
                for side,cut,tr,te,held,minimum in cells(x):
                    key = (problem,name,' & '.join(axes),side)
                    if key not in eligible.index:
                        continue
                    checked += 1
                    part = manifest.get_group(key)
                    np.testing.assert_array_equal(te,part.row)
                    bits = np.array([c=='H' for c in side])
                    target = ((x[:,:2]>cut)==bits).all(1)
                    np.testing.assert_array_equal(tr,np.flatnonzero(~target))
                    self.assertTrue(target[te].all())
                    self.assertTrue(((x[te]>=x[tr].min(0))&(x[te]<=x[tr].max(0))).all())
                    self.assertGreaterEqual(minimum,3)
                    iid = np.setdiff1d(np.r_[tr,te],part.iid_test_row)
                    self.assertEqual(len(iid),len(tr))
                    if problem=='classification':
                        self.assertEqual(set(y[iid]),set(y))
                        self.assertEqual(set(y[tr]),set(y))
                    clip,d,band,gap = diagnostic(x,tr,te,cut,side)
                    self.assertFalse(((clip[:,:2]>cut)==bits).all(1).any())
                    np.testing.assert_array_equal((clip!=x[te]).sum(1),np.ones(len(te)))
                    np.testing.assert_allclose(part.distance,d)
                    np.testing.assert_array_equal(part.band,band)
                    np.testing.assert_allclose(part.gap,gap,atol=1e-12)
            self.assertEqual(checked,count)
        for scope,n,total in [('classification',8,81),('regression',9,206),('small',11,142)]:
            scores = pd.read_csv('composition_'+scope+'.csv')
            panels = scores.groupby(KEY+['track'])
            self.assertEqual(len(panels),total)
            self.assertTrue(panels.size().eq(n).all())
            self.assertTrue(panels.model.nunique().eq(n).all())
            np.testing.assert_allclose(panels.ood.rank(),scores['rank'])
            for key,rows in panels:
                gap = manifest.get_group(key[:-1]).gap
                size = len(gap) if key[-1]=='natural' else (gap<=.5).sum()
                self.assertTrue(rows.n_test.eq(size).all())

    def test_guide_column_names(self):
        from pathlib import Path
        import re
        page = Path('guide.html').read_text()
        board = Path('index.html').read_text()
        for columns, anchor in [('columns','metrics'), ('classColumns','classification')]:
            fields = board.split('const '+columns+'=')[1].split(';')[0]
            labels = re.findall(r"\['[^']+','([^']+)'\]",fields)
            section = page.split('<details id="'+anchor+'">')[1].split('</details>')[0]
            titles = re.findall('<h4>(.*?)</h4>',section)
            actual = [item[:-2] for title in titles if title.endswith(('↑','↓'))
                      for item in title.split('　')]
            self.assertTrue(labels)
            self.assertEqual(labels,actual)

    def test_formula_definitions(self):
        import re
        from pathlib import Path
        article = Path('guide.html').read_text().split('<article')[1].split('</article>')[0]
        rules = article.split('<div class="rule">')
        self.assertNotIn('class="expression"', rules[0])
        self.assertEqual(len(rules)-1, article.count('class="expression"'))
        for rule in rules[1:]:
            self.assertRegex(rule, r'^<strong>[^<]+</strong>')
            self.assertEqual(rule.count('class="expression"'), 1)
            self.assertEqual(rule.count('class="symbols"'), 1)
            note = rule.split('<p class="symbols">')[1].split('</p>')[0]
            self.assertIn('display="inline"', note)
            self.assertRegex(note, r'[\u4e00-\u9fff]')

    def test_inline_math_layout(self):
        from pathlib import Path
        html = Path('guide.html').read_text(encoding='utf-8')
        self.assertNotIn('\ufffd', html)
        css = html.split('<style>')[1].split('</style>')[0]
        for rule in css.split('}'):
            if 'math' in rule and 'min-width:100%' in rule:
                self.assertIn('math[display="block"]', rule)
        self.assertIn('math[display="inline"]{display:inline math;width:auto;min-width:0', css)

    def test_core_selection(self):
        import core
        frame = pd.read_csv('core_audit.csv').set_index(core.KEY).sort_index()
        raw = core.coverage().set_index(core.KEY).sort_index()
        pd.testing.assert_frame_equal(raw,frame[raw.columns])
        self.assertEqual(len(frame),627)
        hits = sum((frame[m+'_skill']>=.05)&(frame[m+'_importance']>=.05)
                   for m in ['linear','forest'])
        self.assertTrue((hits==frame.support).all())
        pair = frame.xs('composition',level='family')
        for m in ['linear','forest']:
            np.testing.assert_allclose(pair[m+'_importance'],
                pair[[m+'_axis1',m+'_axis2']].min(axis=1,skipna=False))
        self.assertTrue(frame.apply(core.decision,axis=1).eq(frame.decision).all())
        keep = frame[frame.decision=='core']
        self.assertEqual(keep.groupby(level='problem').size().to_dict(),
                         {'classification':50,'regression':232})
        summary = pd.read_csv('core_summary.csv')
        groups = summary.groupby(['scope','family','model'])
        self.assertTrue(groups.tasks.nunique().eq(1).all())
        self.assertTrue(groups.track.nunique().eq(2).all())
        self.assertEqual(summary.groupby(['scope','family','track']).ngroups,40)

    def test_difficulty(self):
        from difficulty import KEY, LEVELS, levels, distance
        from difficulty_publish import frozen
        self.assertEqual(list(levels(np.array([.25,.5,1,1.01,np.nan]))),
                         ['mild','moderate','hard','extreme','undefined'])
        self.assertTrue(np.isnan(distance(np.array([1,1,1,2]),[0,1,2],[3])).all())
        rows = pd.read_csv('difficulty_splits.csv',float_precision='round_trip')
        self.assertFalse(rows.duplicated(KEY+['row']).any())
        self.assertEqual(len(rows.groupby(KEY)),627)
        np.testing.assert_array_equal(rows.level,levels(rows.distance_iqr.to_numpy()))
        scores = pd.read_csv('difficulty_scores.csv')
        for problem,panel in scores.groupby('problem'):
            keys = KEY+['model','track']
            ref = frozen(problem)
            compare = panel.merge(ref[keys+['ood','n_test']],on=keys,validate='one_to_one')
            self.assertEqual(len(compare),len(ref))
            self.assertEqual(len(compare),len(panel))
            power = 2 if problem=='regression' else 1
            total = 0
            error = 0
            for k in LEVELS+['undefined']:
                n = compare['n_'+k]
                self.assertTrue(compare[k].isna().eq(n==0).all())
                total += n
                error += n*compare[k].fillna(0)**power
            np.testing.assert_array_equal(total,compare.n_test)
            np.testing.assert_allclose((error/total)**(1/power),compare.ood,rtol=1e-4,atol=1e-6)

    def test_two_axis_geometry(self):
        import classification as cls
        from core import KEY, decision
        from geometry import plans, status, diagnostic, ConvexHull
        from difficulty import levels
        rows = pd.read_csv('geometry_splits.csv',float_precision='round_trip').groupby(KEY)
        audit = pd.read_csv('geometry_audit.csv')
        self.assertTrue(audit.apply(decision,axis=1).eq(audit.decision).all())
        self.assertEqual(audit.decision.eq('core').sum(),31)
        seen = set()
        for problem,source in [('classification',cls.tables),('regression',tables)]:
            for name,x,y,axes in source():
                if len(axes)!=2:
                    continue
                for family,side,tr,te in plans(x):
                    if status(x,y,tr,te,problem=='classification')!='eligible':
                        continue
                    key = (problem,family,name,' & '.join(axes),side)
                    seen.add(key)
                    block = rows.get_group(key)
                    np.testing.assert_array_equal(block.row,te)
                    self.assertFalse(np.intersect1d(tr,te).size)
                    iid = np.setdiff1d(np.r_[tr,te],block.iid_test_row)
                    self.assertEqual(len(iid),len(tr))
                    if problem=='classification':
                        self.assertEqual(set(y),set(y[iid]))
                    train,query = x[tr,:2],x[te,:2]
                    lo,hi = train.min(0),train.max(0)
                    clip,d,absolute,bands,gap = diagnostic(x,tr,te,family)
                    np.testing.assert_allclose(block[['clip1','clip2']],clip[:,:2])
                    np.testing.assert_array_equal(block.level,levels(absolute))
                    np.testing.assert_array_equal(block.band,bands)
                    np.testing.assert_allclose(block.gap,gap,atol=1e-10)
                    if family=='joint':
                        self.assertTrue(((query<lo)|(query>hi)).all())
                        np.testing.assert_allclose(clip[:,:2],query.clip(lo,hi))
                    else:
                        self.assertTrue(((query>=lo)&(query<=hi)).all())
                        eq = ConvexHull(train).equations
                        self.assertTrue(((query@eq[:,:2].T+eq[:,2]).max(1)>0).all())
                        np.testing.assert_allclose((clip[:,:2]@eq[:,:2].T+eq[:,2]).max(1),
                                                   0,atol=1e-8)
        self.assertEqual(len(seen),144)
        self.assertEqual(seen,set(rows.groups))
        scores = pd.read_csv('geometry_scores.csv')
        for scope,n in [('small',11),('full',9),('classification',8)]:
            part = scores[scores.scope==scope]
            groups = part.groupby(KEY+['track'])
            self.assertTrue(groups.model.nunique().eq(n).all())
            np.testing.assert_allclose(part['rank'],groups.ood.rank())
            for bins in [('near','middle','far'),('mild','moderate','hard','extreme','undefined')]:
                power = 1 if scope=='classification' else 2
                total = sum(part['n_'+k] for k in bins)
                self.assertTrue(total.eq(part.n_test).all())
                err = sum(part['n_'+k]*part[k].fillna(0)**power for k in bins)
                # Some classifiers return float32 probabilities. Grouped means
                # can round differently from the full-query reduction.
                tol = 4*np.finfo(np.float32).eps if power==1 else 1e-10
                np.testing.assert_allclose((err/total)**(1/power),part.ood,atol=tol,rtol=1e-10)

    def test_kumo_probability_columns(self):
        from classification import ordered_probabilities
        values = np.array([[.3,.1,.6],[.4,.5,.1]])
        actual = ordered_probabilities(values,('1','2','0'),3)
        np.testing.assert_array_equal(actual,[[.6,.3,.1],[.1,.4,.5]])
        for invalid in [('0','0','2'),('0','2'),('0','1','3')]:
            with self.assertRaises(ValueError):
                ordered_probabilities(values,invalid,3)

    def test_v3_pairs(self):
        from v3_pairs import paired,BASE,OOD
        frame = pd.read_csv('seed_scores.csv')
        frame = frame[frame.model.isin([BASE,OOD])]
        result,tables = paired(frame)
        self.assertEqual(len(result),28)
        self.assertTrue((result.adjusted>=result.p).all())
        self.assertTrue((result.wins+result.ties+result.losses==result.datasets).all())
        np.testing.assert_allclose(tables.ood-tables.default,tables.delta)
        keys = ['problem','family','track']
        np.testing.assert_allclose(result.set_index(keys).sort_index().delta,
                                   tables.groupby(keys).delta.mean(),atol=1e-12)
        with self.assertRaises(ValueError):
            paired(frame.iloc[1:])
        pd.testing.assert_frame_equal(pd.read_csv('v3_comparison.csv'),result,
                                      check_exact=False,atol=1e-10)

    def test_extended_roster(self):
        from core import KEY
        import json
        from pathlib import Path
        df = pd.read_csv('extra_scores.csv')
        self.assertFalse(df.duplicated(KEY+['model','track']).any())
        self.assertTrue(np.isfinite(df[['iid','ood']]).all().all())
        self.assertTrue(df[df.foundation].n_rows.le(600).all())
        for problem,rows in df.groupby('problem'):
            cat = problem=='classification'
            natural = rows[rows.track=='natural']
            keys = KEY+['track','n_train','n_test']
            reference = set(rows[rows.model=='TabDPT-1.3'][keys].itertuples(index=False,name=None))
            labels = ['Kumo Tabular Small','Mitra-v2 ICL','Kumo Tabular Medium','TabDPT-1.2',
                      'Kumo Tabular Large','LimiX-2M','TabPFN-3','TabPFN-3 OOD','TabFM 1.0']
            if cat:
                labels.append('Orion-MSP v1.0')
            else:
                self.assertNotIn('Orion-MSP v1.0',set(rows.model))
            for label in labels:
                added = rows[rows.model==label]
                self.assertTrue(added.foundation.all())
                self.assertEqual(set(added[keys].itertuples(index=False,name=None)),reference)
            self.assertEqual(natural.groupby(KEY).ngroups,188 if cat else 583)
            self.assertTrue(natural.groupby(KEY).model.nunique().eq(
                natural.groupby(KEY).n_rows.first().le(600).map({True:23 if cat else 22,False:11})).all())
            for bands in [('near','middle','far'),('mild','moderate','hard','extreme','undefined')]:
                counts = sum(rows['n_'+k] for k in bands)
                np.testing.assert_array_equal(counts,rows.n_test)
                power = 1 if cat else 2
                err = sum(rows['n_'+k]*rows[k].fillna(0)**power for k in bands)
                np.testing.assert_allclose((err/counts)**(1/power),rows.ood,rtol=1e-6,atol=1e-7)
        data = json.loads(Path('index.html').read_text().split('const data=')[1].split(';')[0])
        for scope,panels in data.items():
            n = {'small':33,'full':20}.get(scope,31)
            for group in panels.values():
                entries = group['extended']
                self.assertEqual(len(set(r['model'] for r in entries)),n)
                self.assertEqual(len(entries),n)
                self.assertAlmostEqual(sum(r['rank'][0] for r in entries),n*(n+1)/2)
                original = {r['model']:r['ood'] for r in group['rows']}
                for row in entries:
                    if row['model'] in original:
                        self.assertEqual(row['ood'],original[row['model']])

    def test_trend_equations(self):
        from more_models import ResidualForest
        rng = np.random.default_rng(42)
        x = rng.normal(size=(80,3))
        x[:,2] = 1
        y = 3*x[:,0] + x[:,1]**2
        model = ResidualForest().fit(x,y)
        scale = x.std(axis=0)
        scale[scale==0] = 1
        z = (x-x.mean(axis=0))/scale
        beta = np.linalg.solve(z.T@z + np.eye(3),z.T@(y-y.mean()))
        residual = y-y.mean()-z@beta
        query = x[:5].copy()
        query[:,0] = x[:,0].max()+1
        leaves = model.residual.apply(x)
        estimates = []
        for leaf in model.residual.apply(query):
            estimates.append(np.mean([residual[leaves[:,j]==node].mean()
                                      for j,node in enumerate(leaf)]))
        self.assertEqual(leaves.shape[1],50)
        np.testing.assert_allclose(model.predict(query),
                                   y.mean()+((query-x.mean(axis=0))/scale)@beta+estimates)
        shifted = query.copy()
        shifted[:,0] += 2
        np.testing.assert_allclose(model.predict(shifted)-model.predict(query),2*beta[0]/scale[0])

    def test_signed_rank_and_holm(self):
        import itertools
        from scipy.stats import rankdata
        from seed_stats import signed_rank,holm
        for x in ([1,-1,2,2,-4,0], [1,2,3,4,5], [0,0], [-3,0,1,1,-1]):
            nonzero = np.array([d for d in x if d])
            ranks = rankdata(abs(nonzero))
            states = itertools.product([-1,1],repeat=len(ranks))
            threshold = abs(np.sign(nonzero) @ ranks)
            exact = np.mean([abs(np.dot(signs,ranks))>=threshold for signs in states])
            self.assertAlmostEqual(exact,signed_rank(x))
        np.testing.assert_allclose(holm([.04,.001,.02,.8]),[.08,.004,.06,.8])

    def test_repeated_panels(self):
        from seed_stats import JOIN,COLS,FIXED
        df = pd.read_csv('seed_scores.csv')
        self.assertFalse(df.duplicated(JOIN).any())
        self.assertEqual(len(df[JOIN[:5]].drop_duplicates()),771)
        self.assertTrue(np.isfinite(df[COLS]).all().all())
        for problem,fixed in FIXED.items():
            part = df[df.problem==problem]
            self.assertEqual(set(part.loc[part.fixed,'model']),fixed)
            self.assertTrue(part.loc[part.fixed,COLS].nunique(axis=1).eq(1).all())
        summary = pd.read_csv('seed_summary.csv')
        for (scope,selection,roster),group in summary.groupby(['scope','selection','roster']):
            n = group.datasets.iloc[0]
            test = group[group.model!=group.reference]
            self.assertTrue((test.wins+test.ties+test.losses).eq(n).all())
            np.testing.assert_allclose(group[COLS].mean(axis=1),group.mean_ood,rtol=1e-9)
            np.testing.assert_allclose(group[COLS].std(axis=1),group.seed_sd,atol=1e-7)
            ref = group[group.model==group.reference].mean_ood.item()
            np.testing.assert_allclose(test.mean_ood-ref,test.delta,atol=1e-7)
            if n==1:
                self.assertTrue(test[['p','adjusted','low','high']].isna().all().all())
            else:
                self.assertTrue(test.adjusted.between(0,1).all())
                self.assertTrue((test.adjusted>=test.p).all())

    def test_dataset_elo(self):
        from elo import fit,rate
        from seed_stats import COLS
        # One real win and one prior draw imply odds of three to one.
        ratings = fit(np.array([1.,0.]),1)
        self.assertAlmostEqual(ratings.mean(),1500)
        self.assertAlmostEqual(ratings[0]-ratings[1],400*np.log10(3))
        rows = []
        for name,repeats in [('A',1),('B',8)]:
            for model in ['X','Y']:
                loss = float((name=='A')==(model=='X'))
                rows.extend([dict(dataset=name,model=model,**dict.fromkeys(COLS,loss))]*repeats)
        result = rate(pd.DataFrame(rows))
        for row in result['rows']:
            self.assertEqual(row['elo'],1500)
            self.assertEqual((row['wins'],row['losses']),(1,1))
        summary = pd.read_csv('elo_summary.csv')
        grouped = summary.groupby(['scope','selection','roster'])
        self.assertEqual(grouped.ngroups,280)
        np.testing.assert_allclose(grouped.elo.mean(),1500)
        np.testing.assert_allclose(grouped.rate.mean(),.5)
        np.testing.assert_array_equal(grouped.wins.sum(),grouped.losses.sum())
        n = grouped.elo.transform('size')
        self.assertTrue((summary.wins+summary.ties+summary.losses==summary.datasets*(n-1)).all())
        self.assertTrue(summary.low.isna().eq(summary.datasets==1).all())
        detail = pd.read_csv('elo_datasets.csv')
        by_model = detail.groupby(['scope','selection','roster','model'])
        expected = summary.set_index(['scope','selection','roster','model']).sort_index()
        np.testing.assert_allclose(by_model.ood.mean(),expected.mean_ood)
        for field in ['wins','ties','losses']:
            np.testing.assert_array_equal(by_model[field].sum(),expected[field])
