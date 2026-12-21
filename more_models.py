"""Additional models on the original splits. No task selection by model."""
import argparse
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge, BayesianRidge, HuberRegressor, ElasticNet, Lasso, LogisticRegression
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import SVC, LinearSVR
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
import bench
import classification as cls
import composition
import geometry
import difficulty
from geometry_run import score_task
from core import KEY

BOTH = ('base','pfn','dpt','kumo','mitra','kumo_medium','dpt12','kumo_large','limix','v3','v3ood')
CLASS_ONLY = ('icl1','icl11','orion')


class ResidualForest:
    seed = 42

    def fit(self,x,y):
        self.trend = make_pipeline(StandardScaler(),Ridge()).fit(x,y)
        self.residual = ExtraTreesRegressor(n_estimators=50,random_state=self.seed).fit(x,y-self.trend.predict(x))
        return self

    def predict(self,x):
        return self.trend.predict(x)+self.residual.predict(x)


def baselines(cat,n):
    def scaled(*steps):
        return make_pipeline(StandardScaler(),*steps)
    spline = SplineTransformer(n_knots=5,degree=3,extrapolation='linear',include_bias=False)
    kernel = Nystroem(n_components=min(n,64),random_state=42)
    if cat:
        return {'ExtraTrees':ExtraTreesClassifier(n_estimators=100,random_state=42),
                'HistGB':HistGradientBoostingClassifier(max_iter=60,min_samples_leaf=5,random_state=42),
                'Tree':DecisionTreeClassifier(min_samples_leaf=3,random_state=42),
                'GaussianNB':scaled(GaussianNB()),
                'LDA':scaled(LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')),
                'SVC-RBF':scaled(SVC(probability=True,random_state=42)),
                'Spline-Logit':scaled(spline,LogisticRegression(max_iter=1000)),
                'MLP':scaled(MLPClassifier(hidden_layer_sizes=(64,64),max_iter=3000,random_state=42)),
                'RBF-Logit':scaled(kernel,LogisticRegression(max_iter=1000))}
    def regularized(model):
        return TransformedTargetRegressor(regressor=scaled(model),transformer=StandardScaler())
    return {'Lasso':regularized(Lasso(alpha=.01,max_iter=5000)),
            'ElasticNet':regularized(ElasticNet(alpha=.01,max_iter=5000)),
            'BayesianRidge':scaled(BayesianRidge()),
            'Huber':regularized(HuberRegressor(max_iter=500)),
            'LinearSVR':regularized(LinearSVR(loss='squared_epsilon_insensitive',dual=False,random_state=42,max_iter=3000)),
            'Spline-Ridge':scaled(spline,Ridge()),
            'RBF-Ridge':scaled(kernel,Ridge()),
            'ExtraTrees':ExtraTreesRegressor(n_estimators=100,random_state=42),
            'HistGB':HistGradientBoostingRegressor(max_iter=60,min_samples_leaf=5,random_state=42),
            'Trend+Trees':ResidualForest(),
            'Median':bench.DummyRegressor(strategy='median')}


@lru_cache(None)
def checkpoint(name):
    path = Path('runs/extra',name).resolve()
    digest = json.loads(Path('extra_weights.json').read_text())[name]['sha256']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(name)
    return str(path)


class TabDPT:
    seed = 42

    def __init__(self,cat,version):
        from tabdpt import TabDPTRegressor, TabDPTClassifier
        from recent_fm import verified
        from importlib.metadata import version as package_version
        required = {'1.2':'1.2.0','1.3':'1.3.2'}[version]
        if package_version('tabdpt')!=required:
            raise RuntimeError(f'TabDPT-{version} requires tabdpt=={required}. See README for PYTHONPATH.')
        path = (checkpoint('tabdpt1_3.safetensors') if version=='1.3'
                else str(verified('tabdpt1_2.safetensors').resolve()))
        model = TabDPTClassifier if cat else TabDPTRegressor
        self.model = model(device='cpu',compile=False,use_flash=False,verbose=False,
                           model_weight_path=path)

    def fit(self,x,y):
        self.model.fit(x.copy(),y.copy())
        return self

    def predict(self,x):
        return self.model.predict(x,n_ensembles=1,seed=self.seed).reshape(-1)

    def predict_proba(self,x):
        return self.model.predict_proba(x,seed=self.seed)


@lru_cache(None)
def dpt_model(cat,version):
    return TabDPT(cat,version)


def foundation(kind,cat,seed=42):
    import torch
    torch.set_num_threads(2)
    opts = dict(device='cpu',n_estimators=1,random_state=seed)
    if kind=='orion':
        from recent_fm import orion
        return {'Orion-MSP v1.0':orion(seed)}
    if kind in ('v3','v3ood','limix','tabfm'):
        from research_fm import build
        return build(kind,cat,seed)
    if kind in ('kumo','kumo_medium','kumo_large','mitra'):
        from recent_fm import models
        return models(kind,cat,seed)
    if kind in ('dpt','dpt12'):
        version = '1.3' if kind=='dpt' else '1.2'
        return {'TabDPT-'+version:dpt_model(cat,version)}
    if kind=='pfn':
        from tabpfn import TabPFNClassifier,TabPFNRegressor
        model = TabPFNClassifier if cat else TabPFNRegressor
        tag = 'gn2p4bpt' if cat else 'wyl4o83o'
        name = 'tabpfn-v2-'+('classifier' if cat else 'regressor')+'-'+tag+'.ckpt'
        label = 'TabPFN-v2/'+tag
    else:
        from tabicl import TabICLClassifier as model
        version = '1-20250208' if kind=='icl1' else '1.1-20250506'
        label = 'TabICLv'+version.split('-')[0]
        name = 'tabicl-classifier-v'+version+'.ckpt'
        opts.update(checkpoint_version=name,allow_auto_download=False)
    return {label:model(model_path=checkpoint(name),**opts)}


def plans(x,axes):
    for family,axis,side,_,tr,te,clip,*_ in cls.plans(x,axes):
        yield family,axis,side,tr,te,lambda:clip
    if len(axes)!=2:
        return
    axis = ' & '.join(axes)
    for side,cut,tr,te,*_ in composition.cells(x):
        yield 'composition',axis,side,tr,te,lambda:composition.diagnostic(x,tr,te,cut,side)[0]
    for family,side,tr,te in geometry.plans(x):
        yield family,axis,side,tr,te,lambda:geometry.diagnostic(x,tr,te,family)[0]


def run(problem,kind):
    cat = problem=='classification'
    source = cls if cat else bench
    saved = difficulty.manifest()
    geo = pd.read_csv('geometry_splits.csv').groupby(KEY)
    tiers = pd.read_csv('difficulty_splits.csv').groupby(KEY)
    records = []
    for name,x,y,axes in sorted(source.tables(),key=lambda t:len(t[2])):
        if kind!='base' and len(y)>600:
            continue
        print(name,flush=True)
        for family,axis,side,tr,te,clip in plans(x,axes):
            key = (problem,family,name,axis,side)
            groups = geo if family in ('joint','hull') else saved
            if key not in groups.groups:
                continue
            part = groups.get_group(key)
            tier = part if groups is geo else tiers.get_group(key)
            np.testing.assert_array_equal(te,part.row)
            np.testing.assert_array_equal(te,tier.row)
            pool = np.sort(np.r_[tr,te])
            if cat:
                a,b = train_test_split(pool,train_size=len(tr),stratify=y[pool],random_state=42)
            else:
                order = np.random.default_rng(42).permutation(pool)
                a,b = order[:len(tr)],order[len(tr):]
            np.testing.assert_array_equal(b,part.iid_test_row)
            models = baselines(cat,len(tr)) if kind=='base' else foundation(kind,cat)
            records.extend(score_task(dict(zip(KEY,key)),x,y,tr,te,clip(),a,b,part.band.to_numpy(),
                                      tier.level.to_numpy(),part.gap.to_numpy(),models))
    pd.DataFrame(records).to_csv(f'runs/more-{kind}-{problem}.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind',choices=BOTH+CLASS_ONLY+('tabfm',))
    parser.add_argument('problem',choices=['classification','regression'])
    args = parser.parse_args()
    if args.kind in CLASS_ONLY and args.problem!='classification':
        parser.error('Orion-MSP and TabICL v1 checkpoints are classification only')
    run(args.problem,args.kind)
