"""Run v0.13 tasks without altering previous frozen scores."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import bench
import classification as cls
from core import KEY, probe, decision
from difficulty import LEVELS, levels, models
from geometry import plans, diagnostic, status


def run(problem,kind):
    categorical = problem=='classification'
    source = cls if categorical else bench
    records, splits, coverage, audits = [],[],[],[]
    for name,x,y,axes in sorted(source.tables(),key=lambda t:len(t[2])):
        if len(axes)!=2 or (kind not in ('base','audit') and len(y)>600):
            continue
        print(name,flush=True)
        for family,side,tr,te in plans(x):
            key = (problem,family,name,' & '.join(axes),side)
            task = dict(zip(KEY,key))
            reason = status(x,y,tr,te,categorical)
            coverage.append(dict(**task,n_train=len(tr),n_test=len(te),
                                 excluded=len(y)-len(tr)-len(te),status=reason))
            if reason!='eligible':
                continue
            clip,d,absolute,bands,gap = diagnostic(x,tr,te,family)
            tier = levels(absolute)
            if kind=='audit':
                info = probe((key,x[tr],y[tr],None))
                info.update(n_test=len(te),matched=int((gap<=.5).sum()),
                            median_gap=np.median(gap),coverage=(gap<=.5).mean())
                audits.append(dict(**info,decision=decision(info)))
                continue
            pool = np.sort(np.r_[tr,te])
            if categorical:
                a,b = train_test_split(pool,train_size=len(tr),stratify=y[pool],random_state=42)
                assert len(np.unique(y[a]))==len(np.unique(y))
            else:
                order = np.random.default_rng(42).permutation(pool)
                a,b = order[:len(tr)],order[len(tr):]
            if kind=='base':
                splits.append(pd.DataFrame(dict(**task,row=te,iid_test_row=b,distance=d,
                    distance_iqr=absolute,level=tier,band=bands,gap=gap,
                    clip1=clip[:,0],clip2=clip[:,1])))
            masks = {'natural':gap>=0}
            if sum(gap<=.5)>=10:
                masks['matched'] = gap<=.5
            for label,model in models(problem,kind).items():
                if categorical:
                    iid = cls.loss(y[b],model.fit(x[a],y[a]).predict_proba(x[b]))
                    predict = model.fit(x[tr],y[tr]).predict_proba
                else:
                    iid = bench.rmse(y[b],model.fit(x[a],y[a]).predict(x[b]))/y[a].std()
                    predict = model.fit(x[tr],y[tr]).predict
                pred,base = predict(x[te]),predict(clip)
                def loss(mask,p):
                    if not mask.any():
                        return np.nan
                    target = y[te][mask]
                    return (cls.loss(target,p[mask]) if categorical else
                            bench.rmse(target,p[mask])/y[tr].std())
                for track,mask in masks.items():
                    raw,boundary = loss(mask,pred),loss(mask,base)
                    row = dict(**task,model=label,track=track,n_train=len(tr),n_test=mask.sum(),
                               n_rows=len(y),iid=iid,ood=raw,gain=1-raw/boundary if boundary else np.nan)
                    if categorical:
                        row.update(cls.scores(y[te][mask],pred[mask]),classes=len(np.unique(y)),
                                   test_classes=len(np.unique(y[te][mask])))
                    else:
                        outside = mask & ((y[te]<y[tr].min())|(y[te]>y[tr].max()))
                        row.update(outside=loss(outside,pred),n_outside=outside.sum(),
                                   degradation=raw*y[tr].std()/(iid*y[a].std()) if iid else np.nan)
                    for k in ['near','middle','far',*LEVELS,'undefined']:
                        group = mask & ((bands if k in ('near','middle','far') else tier)==k)
                        row['n_'+k],row[k] = group.sum(),loss(group,pred)
                    records.append(row)
    prefix = 'runs/geo-'+problem+'-'
    if kind=='audit':
        pd.DataFrame(audits).to_csv(prefix+'audit.csv',index=False)
        pd.DataFrame(coverage).to_csv(prefix+'coverage.csv',index=False)
    else:
        pd.DataFrame(records).to_csv(prefix+kind+'.csv',index=False)
        if splits:
            pd.concat(splits).to_csv(prefix+'splits.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind',choices=['base','audit','tabicl','tabpfn'])
    Path('runs').mkdir(exist_ok=True)
    kind = parser.parse_args().kind
    for problem in ('classification','regression'):
        run(problem,kind)
