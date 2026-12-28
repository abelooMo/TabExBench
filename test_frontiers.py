import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import bench
import classification
from core import KEY
from frontiers import tasks
from front_publish import validate


class Frontiers(unittest.TestCase):
    def test_rebuild(self):
        saved = pd.read_csv('front_splits.csv').fillna('').set_index(KEY)
        seen = set()
        for problem, source in [('classification',classification),('regression',bench)]:
            cat = problem=='classification'
            for name,x,y,axes in source.tables():
                if len(y)>600:
                    continue
                shared = {}
                for key,X,tr,te,clip,a,b,_,_,gap,ref,edge,dist in tasks(x,y,axes,cat,[]):
                    family,axis,side = key
                    index = problem,family,name,axis,side
                    row = saved.loc[index]
                    seen.add(index)
                    for field, ids in [('train',tr),('test',te),('ref',ref),('iid_train',a),
                                       ('iid_test',b),('matched',te[gap<=.5])]:
                        self.assertEqual(row[field],' '.join(map(str,ids)))
                    for train,test in [(tr,te),(a,b)]:
                        ids = np.r_[ref,train,test]
                        self.assertEqual(len(ids),len(np.unique(ids)))
                    self.assertEqual((len(tr),len(te)),(len(a),len(b)))
                    self.assertTrue((dist>0).all())
                    self.assertAlmostEqual(edge,row.edge)
                    np.testing.assert_allclose(dist,np.fromstring(row.distance,sep=' '))
                    if family.startswith('progress'):
                        sign = 1 if side=='high' else -1
                        np.testing.assert_allclose(clip[:,0]*sign,edge)
                        np.testing.assert_allclose(dist,sign*x[te,0]-edge)
                        self.assertGreater(edge,shared.get(side,-np.inf))
                        shared[side] = edge
                        for label in ['test','iid_train','iid_test','matched']:
                            self.assertEqual(row[label],shared.setdefault((side,label),row[label]))
                        self.assertEqual(len(tr),shared.setdefault((side,'n'),len(tr)))
                    elif family=='conditional':
                        self.assertTrue((x[te,:2]>=x[tr,:2].min(0)).all())
                        self.assertTrue((x[te,:2]<=x[tr,:2].max(0)).all())
                        np.testing.assert_allclose(abs(clip[:,0]-x[te,0]),dist,atol=1e-12)
                    else:
                        center,scale = x[ref,:2].mean(0),x[ref,:2].std(0)
                        np.testing.assert_allclose(np.linalg.norm((clip[:,:2]-center)/scale,axis=1),edge)
                        if family=='radial':
                            shared['hidden'] = row
                        else:
                            for field in ['train','test','ref','matched','iid_train','iid_test']:
                                self.assertEqual(row[field],shared['hidden'][field])
                            np.testing.assert_allclose(X[te,-1],dist+edge)
                            np.testing.assert_allclose(clip[:,-1],edge)
        self.assertEqual(seen,set(saved.index))
        self.assertEqual(len(saved),420)

    def test_scores(self):
        scores = pd.read_csv('front_scores.csv')
        validate(scores,pd.read_csv('front_splits.csv'))
        data = json.loads(Path('index.html').read_text().split('const frontData=')[1].split(';')[0])
        for (problem,family,track),rows in scores.groupby(['problem','family','track']):
            board = data['small' if problem=='regression' else problem][family+track]
            self.assertEqual(board['tasks']*5,len(rows))
            for item in board['rows']:
                group = rows[rows.model==item['model']]
                self.assertAlmostEqual(group.groupby('dataset').ood.mean().mean(),item['ood'][0])

    def test_fixed_scale(self):
        comparisons = pd.read_csv('front_comparisons.csv')
        self.assertEqual(len(comparisons),100)
        self.assertTrue(comparisons.adjusted.between(comparisons.p,1).all())
        scores = pd.read_csv('front_scores.csv').merge(pd.read_csv('front_splits.csv')[KEY+['train_std']],on=KEY)
        cols = ['seed_42','seed_17','seed_2025']
        scores['raw'] = scores[cols].mean(axis=1)*scores.train_std.fillna(1)
        keys = ['problem','track','model','dataset','axis','side']
        base = scores[scores.family=='progress50'].set_index(keys)
        end = scores[scores.family=='progress90'].set_index(keys)
        expected = ((end.raw-base.raw)/base.train_std.fillna(1)).groupby(keys[:4]).mean().groupby(keys[:3]).mean()
        actual = comparisons[comparisons.end=='progress90'].set_index(keys[:3]).change
        np.testing.assert_allclose(actual.sort_index(),expected.sort_index(),atol=1e-12)
