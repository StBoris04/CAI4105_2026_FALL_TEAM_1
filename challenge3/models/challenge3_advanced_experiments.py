"""Train-only five-fold comparison of regularized ALS and interaction ridge."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def biases(A, ru=3., ri=3.):
    mask = np.isfinite(A)
    Z = np.nan_to_num(A)
    mu = np.nanmean(A)
    b, c = np.zeros(A.shape[0]), np.zeros(A.shape[1])
    for _ in range(15):
        c = (Z.sum(0)-mu*mask.sum(0)-b@mask)/(mask.sum(0)+ri)
        b = (Z.sum(1)-mu*mask.sum(1)-mask@c)/(mask.sum(1)+ru)
    return mu+b[:,None]+c[None,:]


def als(A, k, reg, seed=42, epochs=15):
    base = biases(A)
    R, m = A-base, np.isfinite(A)
    rng = np.random.default_rng(seed)
    P = rng.normal(0,.1,(A.shape[0],k))
    Q = rng.normal(0,.1,(A.shape[1],k))
    I = reg*np.eye(k)
    for _ in range(epochs):
        for u in range(A.shape[0]):
            V = Q[m[u]]
            P[u] = np.linalg.solve(V.T@V+I,V.T@R[u,m[u]])
        for i in range(A.shape[1]):
            V = P[m[:,i]]
            Q[i] = np.linalg.solve(V.T@V+I,V.T@R[m[:,i],i])
    return base+P@Q.T


def implicit_ridge(A, reg, kind):
    # Fit residuals from training-only binary interaction profiles.
    # Exclude target item from features for both fitting and prediction.
    if kind == 'item':
        return implicit_ridge(A.T,reg,'user').T
    base = biases(A)
    R, M, pred = A-base, np.isfinite(A).astype(float), base.copy()
    for j in range(A.shape[1]):
        obs = M[:,j].astype(bool)
        if not obs.any(): continue
        X = np.delete(M,j,axis=1)
        X = X/np.sqrt(np.maximum(X.sum(1,keepdims=True),1))
        Z = X[obs]
        alpha = np.linalg.solve(Z@Z.T+reg*np.eye(len(Z)),R[obs,j])
        pred[:,j] += X@Z.T@alpha
    return pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train',type=Path,default=Path(__file__).resolve().parent.parent/'data'/'challenge3_train.csv')
    p.add_argument('--output',type=Path,default=Path('advanced_cv_results.csv'))
    args = p.parse_args()
    df = pd.read_csv(args.train)
    users, items = pd.Index(sorted(df.user_id.unique())), pd.Index(sorted(df.item_id.unique()))
    u,i,y = users.get_indexer(df.user_id), items.get_indexer(df.item_id), df.rating.to_numpy(float)
    folds = []
    for tr,va in KFold(5,shuffle=True,random_state=42).split(df):
        A = np.full((len(users),len(items)),np.nan)
        A[u[tr],i[tr]] = y[tr]
        assert np.isnan(A[u[va],i[va]]).all()
        folds.append((A,va))
    rows = []
    def evaluate(name,params,fn):
        scores = [np.sqrt(np.mean((np.clip(fn(A)[u[va],i[va]],1,5)-y[va])**2)) for A,va in folds]
        rows.append({'model':name,'parameters':params,'mean_rmse':np.mean(scores),'std_rmse':np.std(scores),**{f'fold_{j+1}':v for j,v in enumerate(scores)}})
    evaluate('Global mean','',lambda A:np.full(A.shape,np.nanmean(A)))
    for ru in [1,3,6,10]:
        for ri in [1,3,6,10]:
            evaluate('Bias',f'user={ru}, item={ri}',lambda A:biases(A,ru,ri))
    for k in [2,5,10,20,50]:
        for reg in [1,3,6,10]:
            evaluate('ALS',f'k={k}, reg={reg}',lambda A:als(A,k,reg))
    for kind in ['user','item']:
        for reg in [.1,.3,1,3,10]:
            evaluate('Interaction ridge',f'kind={kind}, reg={reg}',lambda A:implicit_ridge(A,reg,kind))
    result = pd.DataFrame(rows).sort_values('mean_rmse')
    result.to_csv(args.output,index=False)
    print(result.groupby('model',sort=False).head(1).to_string(index=False))
    print('\nTop 10 configurations:\n',result.head(10).to_string(index=False))

if __name__ == '__main__':
    main()
