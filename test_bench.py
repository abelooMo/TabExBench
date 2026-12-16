import unittest
from bench import tables, split, match, np, pd


class Protocol(unittest.TestCase):
    def test_manifest(self):
        saved = pd.read_csv('splits.csv')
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
                    if sum(gap <= .5) < 10:
                        self.assertEqual((name, axis, side), ('UCI/real_estate_valuation_data_set', 'mrt', 'high'))
                    np.testing.assert_array_equal(task.iid_test_row, np.random.default_rng(42).permutation(len(y))[len(tr):])
                    count += 1
        self.assertEqual(count, 72)

    def test_results(self):
        df = pd.read_csv('tasks.csv')
        self.assertEqual(len(df), 858)
        self.assertEqual(df.dataset.nunique(), 20)
        self.assertEqual(df.groupby('track').size().to_dict(), {'matched': 426, 'natural': 432})
        self.assertTrue((df.n_test >= 10).all())
        self.assertTrue(np.isfinite(df[['iid', 'ood']]).all().all())
        self.assertTrue((df.n_near + df.n_middle + df.n_far == df.n_test).all())
        self.assertTrue((df[df.model.isin(['Mean','Tree','Forest'])].response == 0).all())
