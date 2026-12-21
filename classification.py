"""Closed-set classification under frozen feature-only extrapolation splits."""
import argparse
import hashlib
import tarfile
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from bench import match, split
from expanded import geometry, KEY

# Target, candidate numeric axes, additional numeric columns, categorical controls
SPECS = {
    'datasets/iris': ('Species','Sepal.Length Sepal.Width','Petal.Length Petal.Width',''),
    'MASS/fgl': ('type','RI Na','Mg Al Si K Ca Ba Fe',''),
    'MASS/crabs': ('sp','FL CW','RW CL BD','sex'),
    'MASS/cats': ('Sex','Bwt Hwt','',''),
    'MASS/Pima.tr': ('type','age bmi','npreg glu bp skin ped',''),
    'MASS/birthwt': ('low','age lwt','smoke ht ui',''),
    'boot/urine': ('r','gravity ph','osmo cond urea calc',''),
    'rpart/kyphosis': ('Kyphosis','Age Start','Number',''),
    'vcd/Arthritis': ('Improved','Age','','Treatment Sex'),
    'datasets/infert': ('case','age parity','induced spontaneous','education'),
    'sklearn/wine': ('target','alcohol malic_acid','',''),
    'sklearn/breast_cancer': ('target','mean_radius mean_texture','',''),
}
METRICS = ['iid','ood','accuracy','balanced','f1','auc','near','middle','far','gain','rank']


def tables():
    archive = distribution('pydataset').locate_file('pydataset/resources.tar.gz')
    with tarfile.open(archive) as tar:
        for name, (target, axes, extra, cats) in SPECS.items():
            if name.startswith('sklearn/'):
                df = (load_wine if name.endswith('wine') else load_breast_cancer)(as_frame=True).frame
                df.columns = df.columns.str.replace(' ', '_')
                columns = axes.split()+[c for c in df if c not in axes.split()+[target]]
            else:
                df = pd.read_csv(tar.extractfile(f'resources/rdata/csv/{name}.csv'), index_col=0, keep_default_na=False, na_values=['NA',''])
                columns = axes.split()+extra.split()+cats.split()
            df = df[columns+[target]].dropna()
            x = pd.get_dummies(df[columns], columns=cats.split(), dtype=float)
            yield name, x.to_numpy(float), np.unique(df[target], return_inverse=True)[1], axes.split()


def plans(x, axes):
    for j, axis in enumerate(axes):
        for sign, side in [(1,'high'),(-1,'low')]:
            tr, te, edge, _ = split(sign*x[:, j])
            clipped = x[te].copy()
            clipped[:,j] = sign*edge
            yield 'axis',axis,side,x[:,j],tr,te,clipped,x,j
    yield from geometry(x, axes)


def models():
    return dict(Prior=DummyClassifier(strategy='prior'),
                Logistic=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),
                KNN=make_pipeline(StandardScaler(),KNeighborsClassifier()),
                Forest=RandomForestClassifier(n_estimators=100, random_state=42),
                CatBoost=CatBoostClassifier(iterations=150, depth=5, learning_rate=.05,
                    random_seed=42, thread_count=1, verbose=False, allow_writing_files=False),
                XGBoost=XGBClassifier(n_estimators=150, max_depth=5, learning_rate=.05,
                    n_jobs=1, tree_method='hist', random_state=42))


def ordered_probabilities(values,columns,n_classes):
    labels = [int(c) for c in columns]
    if sorted(labels)!=list(range(n_classes)):
        raise ValueError('Unexpected Kumo class labels')
    return values[:,[labels.index(i) for i in range(n_classes)]]


def loss(y, p):
    return -np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean() if len(y) else np.nan


def scores(y,p):
    pred = p.argmax(1)
    labels = np.unique(y)
    auc = np.mean([roc_auc_score(y==k,p[:,k]) for k in labels]) if len(labels)>1 else np.nan
    return dict(ood=loss(y,p),accuracy=np.mean(y==pred),
                balanced=np.mean([np.mean(pred[y==k]==k) for k in labels]),
                f1=f1_score(y,pred,labels=labels,average='macro',zero_division=0),auc=auc)


def predict(reg,x,y,tr,te,clipped,a,b,masks,bands):
    iid = loss(y[b],reg.fit(x[a],y[a]).predict_proba(x[b]))
    reg.fit(x[tr],y[tr])
    p,c = reg.predict_proba(x[te]),reg.predict_proba(clipped)
    for prob in (p,c):
        if not np.allclose(prob.sum(1),1,atol=1e-5) or np.any(prob<0):
            raise ValueError('Invalid class probabilities')
    for track,mask in masks.items():
        row = scores(y[te][mask],p[mask])
        base = loss(y[te][mask],c[mask])
        for band in ['near','middle','far']:
            idx = mask & (bands==band)
            row[band] = loss(y[te][idx],p[idx])
        yield dict(track=track,iid=iid, gain=1-row['ood']/base if base else np.nan,
                   n_test=mask.sum(),test_classes=len(np.unique(y[te][mask])),**row)


def run(factory=models, output='runs/class-base.csv'):
    results,manifest,coverage = [],[],[]
    for name,x,y,axes in tables():
        print(name,flush=True)
        k = len(np.unique(y))
        for family,axis,side,v,tr,te,clip,coords,j in plans(x,axes):
            task = dict(family=family,dataset=name,axis=axis,side=side)
            counts = np.bincount(y[tr],minlength=k)
            eligible = counts.min()>=2
            coverage.append(dict(**task,classes=k,n_train=len(tr),n_test=len(te),
                                 min_train_class=counts.min(),eligible=eligible))
            if not eligible:
                continue
            a,b = train_test_split(np.arange(len(y)),train_size=len(tr),stratify=y,random_state=42)
            assert len(np.unique(y[a])) == k
            _,gap = match(coords[tr],coords[te],j)
            masks = {'natural':np.ones(len(te),bool)}
            if sum(gap<=.5)>=10:
                masks['matched'] = gap<=.5
            delta = v[te]-v[te].clip(v[tr].min(),v[tr].max())
            bands = np.empty(len(te),dtype='U6')
            levels = v[te].round(10) if family=='projection' else v[te]
            for sign in [-1,1]:
                mask=delta*sign>0
                values=np.unique(levels[mask]*sign)
                labels=['near','far'] if len(values)==2 else ['near','middle','far']
                for band,group in zip(labels,np.array_split(values,len(labels))):
                    bands[mask & np.isin(levels*sign,group)]=band
            manifest.append(pd.DataFrame(dict(**task,row=te,iid_test_row=b,gap=gap,band=bands)))
            for model,reg in factory().items():
                for row in predict(reg,x,y,tr,te,clip,a,b,masks,bands):
                    results.append(dict(**task,model=model,n_train=len(tr),classes=k,**row))
        pd.DataFrame(results).to_csv(output,index=False)
    if factory is models:
        pd.DataFrame(coverage).to_csv('class_coverage.csv',index=False)
        pd.concat(manifest).to_csv('class_splits.csv',index=False)


if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['tabicl','tabpfn'])
    parser.add_argument('--composition',action='store_true')
    args=parser.parse_args()
    if args.model:
        import torch
        torch.set_num_threads(2)
        if args.model=='tabicl':
            from tabicl import TabICLClassifier as Model
            label='TabICLv2'
        else:
            from tabpfn import TabPFNClassifier as Model
            label='TabPFN-v2'
        filename, digest = {
            'tabicl': ('tabicl-classifier-v2-20260212.ckpt',
                       'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'),
            'tabpfn': ('tabpfn-v2-classifier-finetuned-zk73skhh.ckpt',
                       'cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49')
        }[args.model]
        checkpoint = Path('runs') / filename
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
            raise ValueError('Unexpected classifier checkpoint')
        def factory():
            return {label:Model(model_path=str(checkpoint.resolve()),device='cpu',
                                n_estimators=1,random_state=42)}
        if args.composition:
            from composition import run as evaluate_composition
            evaluate_composition('classification',factory,'runs/comp-'+args.model+'-class.csv')
        else:
            run(factory,'runs/'+args.model+'-class.csv')
    elif args.composition:
        from composition import run as evaluate_composition
        evaluate_composition('classification')
    else:
        run()
