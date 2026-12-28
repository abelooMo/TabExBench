"""Paired extrapolation panels on the frozen small-table registry."""
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import bench
import classification as cls
from core import KEY
from difficulty import levels
from geometry_run import score_task
from more_models import foundation

STEPS = tuple(range(50,100,10))
FAMILIES = [f'progress{p}' for p in STEPS]+['conditional','radial','explicit']
KINDS = ('linear','forest','kumo','v3','v3ood')


def proposals(x,axes):
    order = np.random.default_rng(42).permutation(len(x))
    for sign,side in [(1,'high'),(-1,'low')]:
        v = sign*x[:,0]
        te = np.flatnonzero(v>np.quantile(v,.9))
        group = []
        for p in STEPS:
            pool = order[v[order]<=np.quantile(v,p/100)]
            if p==50:
                n = len(pool)
            anchor = pool[v[pool].argmax()]
            tr = np.sort(np.r_[anchor,pool[pool!=anchor][:n-1]])
            clip = x[te].copy()
            clip[:,0] = sign*v[tr].max()
            group.append((f'progress{p}',tr,te,v,clip))
        yield axes[0],side,order[:0],group
    if len(axes)<2:
        return
    ref,pool = np.split(order,[len(order)//4])
    axis = ' & '.join(axes)
    a = x[ref,1]
    slope = ((a-a.mean()) @ (x[ref,0]-x[ref,0].mean())) / (len(a)*a.var()) if a.var() else 0.
    pred = x[ref,0].mean()+slope*(x[:,1]-a.mean())
    for sign,side in [(1,'high'),(-1,'low')]:
        v = sign*(x[:,0]-pred)
        cut = np.quantile(v[pool],.7)
        tr = np.sort(pool[v[pool]<=cut])
        inside = ((x[:,:2]>=x[tr,:2].min(0)) & (x[:,:2]<=x[tr,:2].max(0))).all(1)
        te = np.sort(pool[(v[pool]>cut)&inside[pool]])
        clip = x[te].copy()
        clip[:,0] = pred[te]+sign*v[tr].max()
        yield axis,side,ref,[('conditional',tr,te,v,clip)]
    center,scale = x[ref,:2].mean(0),x[ref,:2].std(0)
    z = (x[:,:2]-center)/np.where(scale>0,scale,1.)
    v = np.linalg.norm(z,axis=1)
    cut = np.quantile(v[pool],.7)
    tr,te = [np.sort(pool[m]) for m in (v[pool]<=cut,v[pool]>cut)]
    clip = x[te].copy()
    clip[:,:2] = center+(x[te,:2]-center)*(v[tr].max()/v[te,None])
    yield axis,'outer',ref,[(k,tr,te,v,clip) for k in ['radial','explicit']]


def tasks(x,y,axes,cat,audit):
    for axis,side,ref,group in proposals(x,axes):
        family,tr,te,_,_ = group[0]
        pool = np.setdiff1d(np.arange(len(x)),ref)
        reason = ''
        if len(te)<10 or len(tr)<15:
            reason='size'
        elif len(ref) and (x[ref,:2].std(0)==0).any():
            reason='reference_constant'
        elif any(v[t].std()<1e-12 or (v[q].min()-v[t].max())<=1e-12 for _,t,q,v,_ in group):
            reason='degenerate'
        elif len(group)==5 and len(set(v[t].max() for _,t,_,v,_ in group))<5:
            reason='repeated_boundary'
        elif cat and any(np.bincount(y[t],minlength=int(y.max())+1).min()<2 for _,t,*_ in group):
            reason='class_support'
        elif not cat and any(y[t].std()==0 for _,t,*_ in group):
            reason='target_constant'
        if not reason:
            try:
                a,b=train_test_split(pool,train_size=len(tr),test_size=len(te),random_state=42,
                                     stratify=y[pool] if cat else None)
                if cat and len(np.unique(y[a]))!=len(np.unique(y)):
                    reason='iid_class'
                if not cat and not y[a].std():
                    reason='iid_constant'
            except ValueError:
                reason='iid_size'
        for k,*_ in group:
            audit.append(dict(family=k,axis=axis,side=side,n_train=len(tr),n_test=len(te),status=reason or 'eligible'))
        if reason:
            continue
        omit=[0,1] if side=='outer' else [0]
        gap=np.maximum.reduce([bench.match(x[t],x[te],omit)[1] for _,t,*_ in group]) if x.shape[1]>len(omit) else np.zeros(len(te))
        for k,t,q,v,clip in group:
            edge=v[t].max()
            dist=v[q]-edge
            iqr=np.diff(np.percentile(v[t],[25,75]))[0]
            tier=levels(dist/iqr if iqr>0 else np.full(len(q),np.nan))
            values=np.unique(dist)
            names=['near','far'] if len(values)==2 else ['near','middle','far']
            bands=np.empty(len(q),dtype='U6')
            for name,chunk in zip(names,np.array_split(values,len(names))):
                bands[np.isin(dist,chunk)]=name
            features=x
            if k=='explicit':
                features=np.column_stack((x,v))
                clip=np.column_stack((clip,np.full(len(te),edge)))
            yield (k,axis,side),features,t,q,clip,a,b,bands,tier,gap,ref,edge,dist


def estimator(kind,cat,seed):
    if kind in ('linear','forest'):
        label='Forest' if kind=='forest' else ('Logistic' if cat else 'Ridge')
        model=(cls if cat else bench).models()[label]
        if kind=='forest':
            model.set_params(random_state=seed)
        return label,model
    return next(iter(foundation(kind,cat,seed).items()))


def run(kind,problem):
    cat=problem=='classification'
    records,coverage,splits=[],[],[]
    for dataset,x,y,axes in sorted((cls if cat else bench).tables(),key=lambda r:len(r[2])):
        if len(y)>600:
            continue
        print(dataset,flush=True)
        audit=[]
        for key,X,tr,te,clip,a,b,bands,tier,gap,ref,edge,dist in tasks(x,y,axes,cat,audit):
            meta=dict(zip(KEY,(problem,key[0],dataset,*key[1:])))
            if kind=='manifest':
                encode=lambda ids:' '.join(map(str,ids))
                splits.append(dict(**meta,ref=encode(ref),train=encode(tr),test=encode(te),
                     iid_train=encode(a),iid_test=encode(b),matched=encode(te[gap<=.5]),edge=edge,
                     train_std=np.nan if cat else y[tr].std(),distance=encode(dist)))
                continue
            label,m=estimator(kind,cat,42)
            rows=list(score_task(meta,X,y,tr,te,clip,a,b,bands,tier,gap,{label:m}))
            for seed in [17,2025]:
                if kind!='linear':
                    _,m=estimator(kind,cat,seed)
                    m.fit(X[tr],y[tr])
                    pred=m.predict_proba(X[te]) if cat else m.predict(X[te])
                for row in rows:
                    mask=gap<=(.5 if row['track']=='matched' else np.inf)
                    row['seed_'+str(seed)]=row['ood'] if kind=='linear' else (
                        cls.loss(y[te][mask],pred[mask]) if cat else bench.rmse(y[te][mask],pred[mask])/y[tr].std())
                # Rows are independent of the model objects reused for inference.
            records.extend(rows)
        coverage.extend(dict(problem=problem,dataset=dataset,**r) for r in audit)
    if kind=='manifest':
        return coverage,splits
    pd.DataFrame(records).to_csv(f'runs/front-{kind}-{problem}.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=(*KINDS,'manifest'))
    args=parser.parse_args()
    from pathlib import Path
    Path('runs').mkdir(exist_ok=True)
    out=[run(args.kind,p) for p in ['classification','regression']]
    if args.kind=='manifest':
        for i,name in enumerate(['coverage','splits']):
            pd.DataFrame(out[0][i]+out[1][i]).to_csv('front_'+name+'.csv',index=False)
