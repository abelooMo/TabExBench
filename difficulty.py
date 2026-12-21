"""Absolute distance bins, evaluated on frozen OOD splits."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import bench
import classification as cls
from composition import cells
from core import KEY

LEVELS = ['mild','moderate','hard','extreme']


def levels(distance):
    return np.where(np.isfinite(distance),
                    np.array(LEVELS)[np.searchsorted([.25,.5,1.],distance)],'undefined')


def distance(v,tr,te):
    train = v[tr]
    iqr = np.diff(np.percentile(train,[25,75],axis=0),axis=0)[0]
    if np.any(iqr<=0):
        return np.full(len(te),np.nan)
    if v.ndim==1:
        return np.abs(v[te]-v[te].clip(train.min(),train.max()))/iqr
    # Both axes must have a scale for the minimum to be comparable.
    cut = np.median(v,axis=0)
    other = [col[col<=m].max() if q>m else col[col>m].min()
             for col,m,q in zip(train.T,cut,v[te[0]])]
    return (np.abs(v[te]-other)/iqr).min(axis=1)


def manifest():
    reg = pd.concat([pd.read_csv('splits.csv').assign(family='axis'),
                     pd.read_csv('expanded_splits.csv')]).assign(problem='regression')
    return pd.concat([reg,pd.read_csv('class_splits.csv').assign(problem='classification'),
                      pd.read_csv('composition_splits.csv').assign(family='composition')]).groupby(KEY)


def tasks(saved,problem,limit):
    source = cls if problem=='classification' else bench
    for name,x,y,axes in sorted(source.tables(),key=lambda t:len(t[2])):
        if limit and len(y)>600:
            continue
        print(name,flush=True)
        for family,axis,side,v,tr,te,*_ in cls.plans(x,axes):
            key = (problem,family,name,axis,side)
            if key in saved.groups:
                yield key,x,y,tr,te,v
        if len(axes)==2:
            for side,_,tr,te,*_ in cells(x):
                key = (problem,'composition',name,' & '.join(axes),side)
                if key in saved.groups:
                    yield key,x,y,tr,te,x[:,:2]


def models(problem,kind,seed=42):
    categorical = problem=='classification'
    if kind=='base':
        return cls.models() if categorical else bench.models()
    import torch
    torch.set_num_threads(2)
    opts = dict(device='cpu',n_estimators=1,random_state=seed)
    if kind=='tabicl':
        from tabicl import TabICLClassifier, TabICLRegressor
        model = TabICLClassifier if categorical else TabICLRegressor
        label = 'TabICLv2'
        if not categorical:
            opts['allow_auto_download'] = False
    else:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        model = TabPFNClassifier if categorical else TabPFNRegressor
        label = 'TabPFN-v2'
    role = 'classifier' if categorical else 'regressor'
    checkpoint, = Path('runs').glob(kind+'*'+role+'*.ckpt')
    return {label:model(model_path=str(checkpoint.resolve()),**opts)}


def evaluate(problem,kind):
    saved = manifest()
    scores, splits = [],[]
    categorical = problem=='classification'
    for key,x,y,tr,te,v in tasks(saved,problem,kind!='base'):
        part = saved.get_group(key)
        np.testing.assert_array_equal(te,part.row)
        d = distance(v,tr,te)
        assert np.all((d>0)|np.isnan(d))
        bins = levels(d)
        if kind=='base':
            splits.append(part[KEY+['row']].assign(distance_iqr=d,level=bins))
        for name,model in models(problem,kind).items():
            model.fit(x[tr],y[tr])
            pred = model.predict_proba(x[te]) if categorical else model.predict(x[te])
            for track,mask in [('natural',np.ones(len(te),bool)),('matched',part.gap.to_numpy()<=.5)]:
                if track=='matched' and mask.sum()<10:
                    continue
                row = dict(zip(KEY,key),model=name,track=track)
                for band in ['all',*LEVELS,'undefined']:
                    take = mask if band=='all' else mask & (bins==band)
                    row['n_'+band] = take.sum()
                    if take.any():
                        actual = y[te][take]
                        row[band] = (cls.loss(actual,pred[take]) if categorical else
                                     bench.rmse(actual,pred[take])/y[tr].std())
                scores.append(row)
    pd.DataFrame(scores).to_csv(f'runs/levels-{problem}-{kind}.csv',index=False)
    if splits:
        pd.concat(splits).to_csv(f'runs/levels-{problem}-rows.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('problem',choices=['classification','regression'])
    parser.add_argument('kind',choices=['base','tabicl','tabpfn'])
    args = parser.parse_args()
    Path('runs').mkdir(exist_ok=True)
    evaluate(args.problem,args.kind)
