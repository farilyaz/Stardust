import numpy as np,sys
a=np.fromfile('full.bin',dtype='<i4'); W=19+a[18]; a=a[:len(a)//W*W].reshape(-1,W)
h=a[:,:19].astype(float); f=a[:,19:].copy().view('<f4').astype(float)
root,b,stm,ply,dep,beta,grp,cor,sc,doubt,end,ed,quiet=h[:,:13].T; at=h[:,13:18]
ok=(abs(sc)<800)&(at[:,0]<1500)&(at[:,2]<1500); 
root,b,stm,ply,dep,beta,cor,sc,doubt,end,quiet=[v[ok] for v in (root,b,stm,ply,dep,beta,cor,sc,doubt,end,quiet)]; f=f[ok];at=at[ok]
p=lambda s:1/(1+np.exp(-s/200.)); y=np.clip(end-sc,-400,400)
rng=np.random.default_rng(1); R=np.unique(root); folds=np.array_split(rng.permutation(R),5)
def cv(D,lam=30,t=y):
    g=np.zeros(len(y))
    for fo in folds:
        te=np.isin(root,fo); A=D[~te]; g[te]=D[te]@np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@t[~te])
    return g
one=np.ones((len(y),1)); dq=np.c_[one,doubt/100,(doubt/100)**2]
grp4=np.clip(b//8,0,3).astype(int)
byb=np.zeros((len(y),97*4)); F=np.c_[f,one]
for k in range(4): byb[grp4==k,97*k:97*k+97]=F[grp4==k]
W0=rng.normal(size=(97,400))/3; rf=np.maximum(0,F@W0)
P={'network score':sc,'score + constant':sc+cv(one),'score + doubt only':sc+cv(dq),'forecast: linear':sc+cv(F),'forecast: linear, by material':sc+cv(byb),
 'forecast: 400 random features':sc+cv(np.c_[F,rf],300),'real 1-ply search':at[:,0],'real 2-ply search':at[:,1],'real 4-ply search':at[:,2]}
M={'all':y==y,'best move quiet':quiet==1,'best move capture':quiet==0,'node depth 1-3':dep<=3,'node depth 4+':dep>=4}
S={k:np.array([((p(v)-p(end))**2)[root==r].sum() for r in R]) for k,v in P.items()}
n=len(y); print('positions',n,'trees',len(R))
for k,v in P.items():
    e=(p(v)-p(end))**2; print(f'{k:32s}',' '.join(f'{m}: {e[g].mean():.5f}' for m,g in M.items()))
ix=rng.integers(0,len(R),(2000,len(R)))
for k in P:
    bs=1-S[k][ix].sum(1)/S['network score'][ix].sum(1); print(f'{k:32s} {100*(1-S[k].sum()/S["network score"].sum()):5.1f}% [{100*np.quantile(bs,.025):.1f}, {100*np.quantile(bs,.975):.1f}]')
# pruning decisions: would the search really stay at or above beta?
fc=P['forecast: linear, by material']; g=abs(beta)<1500
print('\nDecision "score >= beta + margin, so cut": share of nodes cut when 2% of cuts are wrong')
for nm,m in (('all',g),('depth 1-3',g&(dep<=3)),('depth 4-8',g&(dep>=4)&(dep<=8))):
    res=[]
    for s in (sc,fc):
        o=np.argsort(-(s-beta)[m]); wrong=np.cumsum((end<beta)[m][o])/np.arange(1,m.sum()+1); j=np.where(wrong<=.02)[0]; res.append((j.max()+1)/m.sum() if len(j) else 0)
    print(nm,int(m.sum()),'truly above beta',f'{(end>=beta)[m].mean():.3f}','network',f'{res[0]:.3f}','forecast',f'{res[1]:.3f}')
# does tuning to the tree add anything ON TOP of the forecast?
