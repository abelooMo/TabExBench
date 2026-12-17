"""Hold out a whole two-feature cell, discarding marginal extrapolation."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import bench
import classification as cls

KEY = ['problem','dataset','axis','side']


def cells(x):
    cut = np.median(x[:,:2], axis=0)
    high = x[:,:2] > cut
    for bits in product([False,True], repeat=2):
        held = (high == bits).all(axis=1)
        tr = np.flatnonzero(~held)
        if not len(tr):
            continue
        inside = ((x >= x[tr].min(0)) & (x <= x[tr].max(0))).all(axis=1)
        te = np.flatnonzero(held & inside)
        counts = np.bincount(high[tr] @ [2,1], minlength=4)
        side = ''.join('H' if b else 'L' for b in bits)
        yield side,cut,tr,te,held.sum(),np.delete(counts,2*bits[0]+bits[1]).min()


def diagnostic(x,tr,te,cut,side):
    # Shortest one-coordinate move to an observed level across the cut.
    other = []
    for j in range(2):
        col = x[tr,j]
        other.append(col[col<=cut[j]].max() if side[j]=='H' else col[col>cut[j]].min())
    delta = np.abs(x[te,:2]-other)/x[tr,:2].std(0)
    axis = delta.argmin(1)
    clipped = x[te].copy()
    clipped[np.arange(len(te)),axis] = np.array(other)[axis]
    distance = delta.min(1)
    levels = np.unique(distance)
    labels = ['near','far'] if len(levels)==2 else ['near','middle','far']
    bands = np.empty(len(te),dtype='U6')
    for label, group in zip(labels, np.array_split(levels,len(labels))):
        bands[np.isin(distance,group)] = label
    if x.shape[1] == 2:
        gap = np.zeros(len(te))
    else:
        _,gap = bench.match(x[tr],x[te],[0,1])
    return clipped, distance, bands, gap


def run(problem, factory=None, output=None, limit=None):
    classification = problem=='classification'
    source = cls if classification else bench
    rows, coverage, manifest = [], [], []
    for name,x,y,axes in sorted(source.tables(), key=lambda t:len(t[2])):
        if len(axes)!=2 or (limit and len(y)>limit):
            continue
        print(name,flush=True)
        for side,cut,tr,te,held,minimum in cells(x):
            task = dict(problem=problem,dataset=name,axis=' & '.join(axes),side=side)
            reason = 'eligible'
            if len(tr)<15 or minimum<3:
                reason='sparse_train_cells'
            elif len(te)<10:
                reason='few_in_range_queries'
            elif classification and np.bincount(y[tr],minlength=max(y)+1).min()<2:
                reason='missing_class_support'
            coverage.append(dict(**task,cut1=cut[0],cut2=cut[1],n_train=len(tr),
                                 smallest_cell=minimum,held=held,in_range=len(te),status=reason))
            if reason!='eligible':
                continue
            clipped,distance,bands,gap = diagnostic(x,tr,te,cut,side)
            pool = np.sort(np.r_[tr,te])
            if classification:
                a,b = train_test_split(pool,train_size=len(tr),stratify=y[pool],random_state=42)
                assert len(np.unique(y[a]))==len(np.unique(y))
            else:
                order=np.random.default_rng(42).permutation(pool)
                a,b=order[:len(tr)],order[len(tr):]
            if not output:
                manifest.append(pd.DataFrame(dict(**task,row=te,iid_test_row=b,
                                                  distance=distance,band=bands,gap=gap)))
            build = factory or source.models
            if classification:
                masks={'natural':gap>=0}
                if sum(gap<=.5)>=10:
                    masks['matched']=gap<=.5
                for model,reg in build().items():
                    for r in cls.predict(reg,x,y,tr,te,clipped,a,b,masks,bands):
                        rows.append(dict(**task,model=model,n_train=len(tr),classes=len(np.unique(y)),**r))
            else:
                for r in bench.score(x,y,tr,te,clipped,bands,gap,a,b,task,build):
                    rows.append(dict(**r,scale_ratio=y[tr].std()/y[a].std()))
    if output:
        pd.DataFrame(rows).to_csv(output,index=False)
    else:
        for key,frame in [('scores',pd.DataFrame(rows)),('coverage',pd.DataFrame(coverage)),
                          ('splits',pd.concat(manifest))]:
            frame.to_csv(f'runs/comp-{problem}-{key}.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('problem',choices=['classification','regression'])
    Path('runs').mkdir(exist_ok=True)
    run(parser.parse_args().problem)
