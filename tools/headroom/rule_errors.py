import numpy as np
a=np.loadtxt('risks.csv',delimiter=',',skiprows=1,dtype=np.int64)
names=['reverse futility','razoring','null move','count skip','futility','history skip','exchange skip','late reduction']
rule,d,u,w,r,imp,idx,gap,root=a.T
bins=[(1,3),(4,6),(7,9),(10,16)]
print('rule plies n wrong% (95% by position)')
rng=np.random.default_rng(0)
for k,n in enumerate(names):
  for lo,hi in bins:
    m=(rule==k)&(d>=lo)&(d<=hi)
    if m.sum()<100: continue
    c=np.bincount(root[m],minlength=60);x=np.bincount(root[m],w[m],minlength=60)
    b=[(lambda s:x[s].sum()/max(1,c[s].sum()))(rng.integers(0,60,60)) for _ in range(400)]
    print(f'{n:17s} {lo}-{hi} {m.sum():7d} {100*w[m].mean():.2f} ({100*np.quantile(b,.025):.2f}-{100*np.quantile(b,.975):.2f})')
print('\nshare of checked cuts by rule',{n:round((rule==k).mean(),3) for k,n in enumerate(names)})
print('\nwrong % by doubt quarter (calm to unsure), and by distance to the limit')
for k,n in enumerate(names):
  m=rule==k
  if m.sum()<2000: continue
  q=np.quantile(u[m],[.25,.5,.75]); g=np.digitize(u[m],q); qq=np.quantile(gap[m],[.25,.5,.75]); h=np.digitize(gap[m],qq)
  print(f'{n:17s}',[round(100*w[m][g==i].mean(),2) for i in range(4)],q.astype(int),[round(100*w[m][h==i].mean(),2) for i in range(4)],qq.astype(int))
m=(rule==7)
print('\nlate reductions: by plies taken off', [(int(x),int((r[m]==x).sum()),round(100*w[m][r[m]==x].mean(),2)) for x in np.unique(r[m]) if (r[m]==x).sum()>200])
print('by move number', [(f'{lo}-{hi}',round(100*w[m][(idx[m]>=lo)&(idx[m]<=hi)].mean(),2),int(((idx[m]>=lo)&(idx[m]<=hi)).sum())) for lo,hi in [(2,3),(4,6),(7,12),(13,20),(21,60)]])
# how well can the known facts tell wrong from right? logistic, held-out positions
for k in (0,3,4,6,7):
  m=(rule==k)
  X=np.c_[np.ones(m.sum()),d[m],np.log(d[m]),u[m]/50,np.clip(gap[m],-600,600)/100,np.abs(np.clip(gap[m],-600,600))/100,r[m],imp[m],np.log1p(idx[m])].astype(float);X=np.c_[X,X[:,3]*X[:,4],X[:,6]*X[:,8],X[:,2]*X[:,8]]
  y=w[m].astype(float);te=root[m]%4==0;t=~te
  b=np.zeros(X.shape[1])
  for _ in range(25):
    p=1/(1+np.exp(-np.clip(X[t]@b,-30,30)));H=(X[t].T*(p*(1-p)+1e-6))@X[t]+np.eye(len(b))*.1;b+=np.linalg.solve(H,X[t].T@(y[t]-p)-.1*b)
  s=X[te]@b;o=np.argsort(-s);yy=y[te][o];c=np.cumsum(yy)/max(1,yy.sum())
  print(f'{names[k]:17s} wrong cuts found in the riskiest 1/5/10/20%:',[round(float(c[int(len(c)*f)-1]),2) for f in (.01,.05,.1,.2)],'wrong',int(yy.sum()))
