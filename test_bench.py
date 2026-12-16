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
