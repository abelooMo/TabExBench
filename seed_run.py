"""Fixed-split OOD repeats. Seed 42 is read from the published task scores."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import bench
import classification as cls
import difficulty
import more_models as more
from core import KEY

SEEDS = (42, 17, 2025)
CLASS_ONLY = more.CLASS_ONLY
KINDS = ('trees','tabpfn','tabicl')+tuple(k for k in more.BOTH if k!='mitra')+CLASS_ONLY


def seeded(problem,kind,n,seed):
    cat = problem=='classification'
    if kind in ('base','trees'):
        original = cls.models() if cat else bench.models()
        extra = more.baselines(cat,n)
        for label,model in (original|extra).items():
            if (label in ('Forest','ExtraTrees','Trend+Trees','HistGB'))!=(kind=='trees'):
                continue
            if label=='Trend+Trees':
                model.seed = seed
            else:
                params = {k:seed for k,v in model.get_params().items()
                          if k.endswith(('random_state','random_seed')) and v==42}
                if not params:
                    continue
                model.set_params(**params)
            yield label,model
    else:
        models = (difficulty.models(problem,kind,seed) if kind in ('tabpfn','tabicl')
                  else more.foundation(kind,cat,seed))
        for label,model in models.items():
            if kind in ('dpt','dpt12'):
                model.seed = seed
            yield label,model


def run(kind,problem):
    cat = problem=='classification'
    source = cls if cat else bench
    saved = difficulty.manifest()
    geo = pd.read_csv('geometry_splits.csv').groupby(KEY)
    rows = []
    for name,x,y,axes in sorted(source.tables(),key=lambda t:len(t[2])):
        if kind not in ('base','trees') and len(y)>600:
            continue
        print(name,flush=True)
        for family,axis,side,tr,te,_ in more.plans(x,axes):
            key = (problem,family,name,axis,side)
            groups = geo if family in ('joint','hull') else saved
            if key not in groups.groups:
                continue
            part = groups.get_group(key)
            np.testing.assert_array_equal(te,part.row)
            masks = {'natural':np.ones(len(te),bool)}
            if (part.gap<=.5).sum()>=10:
                masks['matched'] = part.gap.to_numpy()<=.5
            for seed in SEEDS[1:]:
                for label,model in seeded(problem,kind,len(tr),seed):
                    model.fit(x[tr],y[tr])
                    pred = model.predict_proba(x[te]) if cat else model.predict(x[te])
                    if cat and (not np.allclose(pred.sum(1),1,atol=1e-5) or (pred<0).any()):
                        raise ValueError(key)
                    for track,mask in masks.items():
                        truth = y[te][mask]
                        loss = cls.loss(truth,pred[mask]) if cat else bench.rmse(truth,pred[mask])/y[tr].std()
                        rows.append(dict(zip(KEY,key),track=track,model=label,seed=seed,
                                         n_test=len(truth),ood=loss))
    pd.DataFrame(rows).to_csv(f'runs/seed-{kind}-{problem}.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind',choices=KINDS)
    kind = parser.parse_args().kind
    Path('runs').mkdir(exist_ok=True)
    run(kind,'classification')
    if kind not in CLASS_ONLY:
        run(kind,'regression')
