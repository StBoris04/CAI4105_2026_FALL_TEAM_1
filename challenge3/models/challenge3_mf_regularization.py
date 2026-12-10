import numpy as np,pandas as pd
from numba import njit
import argparse
from pathlib import Path
from sklearn.model_selection import KFold
@njit
def epoch(u,i,r,order,mu,b,c,P,Q,reg,bias_reg):
    for t in order:
        a,z=u[t],i[t]
        e=r[t]-mu-b[a]-c[z]-np.dot(P[a],Q[z])
        b[a]+=.01*(e-bias_reg*b[a]); c[z]+=.01*(e-bias_reg*c[z])
        for f in range(P.shape[1]):
            P[a,f]+=.01*(e*Q[z,f]-reg*P[a,f])
            Q[z,f]+=.01*(e*P[a,f]-reg*Q[z,f])
def curve(u,i,r,vu,vi,reg,seed,k=100,bias_reg=None):
    bias_reg=reg if bias_reg is None else bias_reg
    rng=np.random.default_rng(seed);mu=r.mean();b=np.zeros(200);c=np.zeros(200);P=rng.normal(0,.1,(200,k));Q=rng.normal(0,.1,(200,k));out=[]
    for _ in range(100):
        epoch(u,i,r,rng.permutation(len(r)),mu,b,c,P,Q,reg,bias_reg)
        out.append(mu+b[vu]+c[vi]+np.sum(P[vu]*Q[vi],axis=1))
    return np.array(out)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,default=Path(__file__).resolve().parent.parent/'data'/'challenge3_train.csv')
    p.add_argument('--output',type=Path,default=Path('mf_benchmark.csv'))
    args=p.parse_args()
    df=pd.read_csv(args.train);u=pd.Index(sorted(df.user_id.unique())).get_indexer(df.user_id);i=pd.Index(sorted(df.item_id.unique())).get_indexer(df.item_id);r=df.rating.to_numpy(float)
    folds=list(KFold(5,shuffle=True,random_state=42).split(df));results=[]
    for reg,bias_reg in [(0.05,0.05),(0.1,0.1),(0.2,0.2),(0.3,0.3),(0.15,0.05),(0.2,0.05),(0.2,0.1),(0.25,0.1)]:
        vals=[]
        for tr,va in folds:
            pred=np.clip(np.mean([curve(u[tr],i[tr],r[tr],u[va],i[va],reg,s,bias_reg=bias_reg) for s in range(42,47)],axis=0),1,5)
            vals.append(np.sqrt(np.mean((pred-r[va])**2,axis=1)))
        vals=np.array(vals); means=vals.mean(0); j=np.argmin(means)
        print(reg,bias_reg,j+1,means[j],vals[:,j],flush=True)
        results.append(dict(factor_reg=reg,bias_reg=bias_reg,epoch=j+1,mean_rmse=means[j],**{f'fold_{q+1}':v for q,v in enumerate(vals[:,j])}))
    pd.DataFrame(results).sort_values('mean_rmse').to_csv(args.output,index=False)
if __name__=='__main__': main()
