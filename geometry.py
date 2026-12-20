"""Joint two-axis violations and exterior queries of a 2D training hull."""
from itertools import product
import numpy as np
from scipy.spatial import ConvexHull
from bench import split, match


def nearest(points,vertices):
    best = np.full(len(points),np.inf)
    result = np.zeros_like(points)
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        edge = b-a
        t = ((points-a) @ edge / (edge @ edge)).clip(0,1)
        candidate = a + t[:,None]*edge
        dist = np.linalg.norm(points-candidate,axis=1)
        improve = dist<best
        best[improve] = dist[improve]
        result[improve] = candidate[improve]
    return result,best


def plans(x):
    pair = x[:,:2]
    for signs in product([-1,1],repeat=2):
        v = pair*signs
        cut = [split(col)[2] for col in v.T]
        tr = np.flatnonzero((v<=cut).all(1))
        te = np.flatnonzero((v>cut).all(1))
        side = ''.join('H' if s>0 else 'L' for s in signs)
        yield 'joint',side,tr,te
    # Inner cloud plus four marginal anchors preserves both coordinate ranges.
    z = (pair-pair.mean(0))/pair.std(0)
    radius = np.linalg.norm(z,axis=1)
    inside = radius<=np.quantile(radius,.60)
    for col in z.T:
        for end in [col.min(),col.max()]:
            indices = np.flatnonzero(col==end)
            inside[indices[radius[indices].argmin()]] = True
    tr = np.flatnonzero(inside)
    te = np.array([],dtype=int)
    if np.linalg.matrix_rank(z[tr]-z[tr].mean(0))==2:
        hull = ConvexHull(z[tr])
        outside = (z @ hull.equations[:,:2].T+hull.equations[:,2]).max(1)>1e-10
        te = np.flatnonzero(outside & ~inside)
    yield 'hull','outside',tr,te


def diagnostic(x,tr,te,family):
    train = x[tr,:2]
    query = x[te,:2]
    sd = train.std(0)
    iqr = np.diff(np.percentile(train,[25,75],axis=0),axis=0)[0]
    def project(scale):
        if family=='joint':
            point = query.clip(train.min(0),train.max(0))
            return point,np.linalg.norm((point-query)/scale,axis=1)
        v = train/scale
        point,d = nearest(query/scale,v[ConvexHull(v).vertices])
        return point*scale,d
    clipped = x[te].copy()
    clipped[:,:2],dist = project(sd)
    absolute = project(iqr)[1] if (iqr>0).all() else np.full(len(te),np.nan)
    assert (dist>0).all()
    values = np.unique(dist.round(10))
    labels = ['near','far'] if len(values)==2 else ['near','middle','far']
    bands = np.empty(len(te),dtype='U6')
    for label,group in zip(labels,np.array_split(values,len(labels))):
        bands[np.isin(dist.round(10),group)] = label
    gap = match(x[tr],x[te],[0,1])[1] if x.shape[1]>2 else np.zeros(len(te))
    return clipped,dist,absolute,bands,gap


def status(x,y,tr,te,classification):
    if len(tr)<15 or (x[tr,:2].std(0)==0).any():
        return 'insufficient_train'
    if len(te)<10:
        return 'few_queries'
    if classification and np.bincount(y[tr],minlength=max(y)+1).min()<2:
        return 'class_support'
    return 'eligible'
