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
