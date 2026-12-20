"""v0.11 selection. No evaluation scores or held-out targets enter this module."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import bench
import classification as cls
from composition import cells

KEY = ['problem','family','dataset','axis','side']


def decision(row):
    failures = []
    if row['support'] < 1:
        failures.append('weak_signal')
    if row['n_test'] < 15:
        failures.append('few_queries')
    if row['matched'] < 10:
        failures.append('few_matches')
    if row['matched'] * 4 < row['n_test']:
        failures.append('low_overlap')
    return '|'.join(failures) or 'core'


def probe(args):
    key, x, y, j = args
    categorical = key[0]=='classification'
    pair = key[1] in ('composition','joint','hull')
    if categorical:
        folds = StratifiedKFold(min(5,np.bincount(y).min()),shuffle=True,random_state=42)
        linear, forest = LogisticRegression(max_iter=2000), RandomForestClassifier
        base = np.zeros((len(y),len(np.unique(y))))
        loss = cls.loss
    else:
        folds = KFold(5,shuffle=True,random_state=42)
        linear, forest = Ridge(), RandomForestRegressor
        base = np.zeros(len(y))
        loss = bench.rmse
    splits = list(folds.split(x,y))
    for a,b in splits:
        base[b] = np.bincount(y[a])/len(a) if categorical else y[a].mean()
    null = loss(y,base)
    info = dict(zip(KEY,key),n_train=len(y),folds=len(splits),null_error=null,support=0)

    def error(model,design):
        pred = np.empty_like(base)
        for a,b in splits:
            model.fit(design[a],y[a])
            pred[b] = model.predict_proba(design[b]) if categorical else model.predict(design[b])
        return loss(y,pred)

    for label, model in [('linear',make_pipeline(StandardScaler(),linear)),
                         ('forest',forest(n_estimators=50,random_state=42))]:
        full = error(model,x)
        skill = 1-full/null if null else np.nan
        drops = []
        for col in ([0,1] if pair else [j]):
            reduced = error(model,np.delete(x,col,axis=1))
            drops.append(1-full/reduced if reduced else np.nan)
        info[label+'_skill'] = skill
        info[label+'_importance'] = np.min(drops)
        info['support'] += int(skill>=.05 and np.min(drops)>=.05)
        if pair:
            info[label+'_axis1'],info[label+'_axis2'] = drops
            if label=='linear':
                extended = error(model,np.column_stack([x,x[:,0]*x[:,1]]))
                info['product_gain'] = 1-extended/full if full else np.nan
    return info


def jobs(keys):
    for problem, source in [('classification',cls),('regression',bench)]:
        for name,x,y,axes in source.tables():
            if problem=='classification':
                for family,axis,side,_,tr,_,_,coords,j in cls.plans(x,axes):
                    key = (problem,family,name,axis,side)
                    if key in keys:
                        yield key,coords[tr],y[tr],j
            if len(axes)==2:
                for side,_,tr,*_ in cells(x):
                    key = (problem,'composition',name,' & '.join(axes),side)
                    if key in keys:
                        yield key,x[tr],y[tr],0


def coverage():
    reg = pd.concat([pd.read_csv('splits.csv').assign(family='axis'),
                     pd.read_csv('expanded_splits.csv')]).assign(problem='regression')
    df = pd.concat([reg,pd.read_csv('class_splits.csv').assign(problem='classification'),
                    pd.read_csv('composition_splits.csv').assign(family='composition')])
    return df.groupby(KEY).gap.agg(n_test='size',matched=lambda s:(s<=.5).sum(),
                                   median_gap='median').reset_index()


if __name__=='__main__':
    rows = coverage()
    old = pd.concat([pd.read_csv('audit.csv').assign(family='axis'),
                     pd.read_csv('expanded_audit.csv')]).assign(problem='regression',folds=5)
    old = old.rename(columns={'ridge_skill':'linear_skill','ridge_importance':'linear_importance',
                              'null_rmse':'null_error'})
    cols = ['n_train','folds','null_error','linear_skill','linear_importance',
            'forest_skill','forest_importance','support']
    with ProcessPoolExecutor(4) as pool:
        new = pd.DataFrame(pool.map(probe,jobs(set(rows.set_index(KEY).index))))
    audit = pd.concat([old[KEY+cols],new])
    out = rows.merge(audit,on=KEY,validate='one_to_one')
    assert len(out)==len(rows)==627
    out['coverage'] = out.matched/out.n_test
    out['decision'] = out.apply(decision,axis=1)
    out.to_csv('core_audit.csv',index=False)
    print(out.groupby(KEY[:2]).decision.agg(['size',lambda d:(d=='core').sum()]))
