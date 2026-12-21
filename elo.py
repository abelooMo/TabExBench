"""Batch Elo on equal-weight dataset round robins."""
import numpy as np
from scipy.special import expit
from seed_run import SEEDS

CENTER = 1500.
SCALE = 400/np.log(10)


def fit(points, n):
    """Solve the complete-graph Bradley-Terry equations with one prior draw per pair."""
    m = points.shape[-1]
    # Diagonal self matches contribute 1/2 to both sides and cancel.
    target = (points + .5*(m-1))/(n+1) + .5
    strength = np.zeros_like(target,dtype=float)
    idx = np.arange(m)
    for _ in range(24):
        prob = expit(strength[..., :,None]-strength[..., None,:])
        err = target - prob.sum(-1)
        if np.max(abs(err))<1e-10:
            return CENTER+SCALE*strength
        weights = prob*(1-prob)
        laplacian = -weights
        laplacian[...,idx,idx] += weights.sum(-1)
        step = np.linalg.solve(laplacian+1/m,err[...,None])[...,0]
        strength += step
        strength -= strength.mean(-1,keepdims=True)
    raise ArithmeticError('Elo solver did not converge')


def rate(panel):
    cols = ['seed_'+str(s) for s in SEEDS]
    loss = panel.groupby(['dataset','model'])[cols].mean().mean(axis=1).unstack()
    values = loss.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError('Incomplete Elo panel')
    n,m = values.shape
    diff = np.round(values[:,:,None]-values[:,None,:],12)
    wins = (diff<0).sum(-1)
    ties = (diff==0).sum(-1)-1
    losses = (diff>0).sum(-1)
    points = wins+.5*ties
    rating = fit(points.sum(0),n)
    rows = []
    if n>1:
        weights = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=1000)
        unique,reverse = np.unique(weights,axis=0,return_inverse=True)
        boot = fit(unique @ points,n)[reverse]
        low,high = np.quantile(boot,[.025,.975],axis=0)
    for j,name in enumerate(loss.columns):
        row = dict(model=name,elo=float(rating[j]),rate=float(points[:,j].mean()/(m-1)),
                   mean_ood=float(values[:,j].mean()),wins=int(wins[:,j].sum()),
                   ties=int(ties[:,j].sum()),losses=int(losses[:,j].sum()))
        if n>1:
            row.update(low=float(low[j]),high=float(high[j]))
        rows.append(row)
    details = {name:[[float(values[i,j]),int(wins[i,j]),int(ties[i,j]),int(losses[i,j])]
                     for j in range(m)] for i,name in enumerate(loss.index)}
    return dict(rows=rows,tables=details)
