import numpy as np
exec(open('forecast.py').read().split("P={")[0])
g=(abs(beta)<1200)&(dep>=1); idx=np.where(g)[0]
t=(end>=beta)[idx].astype(float); rt=root[idx]; m=np.clip((sc+cor-beta)[idx],-600,600)/100; du=doubt[idx]/100; de=np.minimum(dep[idx],10)/5; ff=f[idx]; bb=grp4[idx]
sig=lambda z:1/(1+np.exp(-np.clip(z,-30,30)))
hinge=np.c_[np.ones(len(m)),m,np.maximum(0,m),np.maximum(0,m-1),np.maximum(0,m-2.5),np.maximum(0,-m),np.maximum(0,-m-1),np.maximum(0,-m-2.5)]
rule=np.c_[hinge,du,du**2,de,du*m,de*m,m/(.3+du),np.eye(4)[bb]]
fz=(ff-ff.mean(0))/(ff.std(0)+.1)
last=np.c_[rule,fz]; lastm=np.c_[last,fz*np.exp(-abs(m))[:,None]]
W0=rng.normal(size=(lastm.shape[1],500))/np.sqrt(20); rfeat=np.c_[lastm,np.tanh(lastm@W0)]
def fit(D,lam):
    o=np.zeros(len(t))
    for fo in folds:
        te=np.isin(rt,fo); A=D[~te]; u=t[~te]; w=np.zeros(A.shape[1])
        for _ in range(12):
            q=sig(A@w); H=(A.T*(q*(1-q)+1e-4))@A+lam*np.eye(len(w)); s=np.linalg.solve(H,A.T@(u-q)-lam*w); w+=s
            if abs(s).max()<1e-4: break
        o[te]=D[te]@w
    return o
C={'score against beta':m,'+ doubt, depth, material':fit(rule,1),'+ last layer':fit(lastm,20),'+ last layer, non-linear':fit(rfeat,60),
   'real 1-ply search':(at[:,0][idx]-beta[idx]),'real 2-ply search':(at[:,1][idx]-beta[idx])}
def share(o,lab,w):  # largest share decided with at most w wrong
    r=np.argsort(-o,kind='stable'); c=np.cumsum(1-lab[r])/np.arange(1,len(r)+1); j=np.where(c<=w)[0]; return (j.max()+1)/len(r) if len(j) else 0
R2=np.unique(rt); by={r:np.where(rt==r)[0] for r in R2}
print('nodes',len(t),'search stays above beta',t.mean().round(3))
print('share of nodes settled without searching      cut at 1% / 2% wrong     give up at 1% / 2% wrong    both at 1%')
base=None
bs=[np.concatenate([by[r] for r in rng.choice(R2,len(R2))]) for _ in range(150)]
keep={}
for k,o in C.items():
    v=[share(o,t,.01),share(o,t,.02),share(-o,1-t,.01),share(-o,1-t,.02)]
    keep[k]=np.array([share(o[b],t[b],.01)+share(-o[b],1-t[b],.01) for b in bs])
    ll='' if 'real' in k or k.startswith('score') else f' logloss {-np.mean(t*np.log(sig(o)+1e-9)+(1-t)*np.log(1-sig(o)+1e-9)):.4f}'
    print(f'{k:30s}',' '.join(f'{x:.3f}' for x in v),f' both {v[0]+v[2]:.3f}',ll)
d=keep['+ last layer']-keep['+ doubt, depth, material']; print('last layer minus rule, both at 1%:',np.quantile(d,[.025,.5,.975]).round(3))
d=keep['+ last layer, non-linear']-keep['+ doubt, depth, material']; print('non-linear minus rule:',np.quantile(d,[.025,.5,.975]).round(3))
