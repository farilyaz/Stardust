# Is the error shared within a tree? Held-out test, split by branch (first three plies).
import numpy as np,sys
a=np.fromfile(sys.argv[1],dtype='<i4'); W=19+a[18]; a=a[:len(a)//W*W].reshape(-1,W)
if len(sys.argv)>2: a=a[(a[:,12]==1)&(abs(a[:,13]-a[:,8])<30)]   # calm: quiet best move, one ply changes little
h=a[:,:19].astype(float); f=a[:,19:].copy().view('<f4').astype(float)
root,b,stm,ply,dep,beta,grp,cor,sc,doubt,end,ed,quiet=h[:,:13].T; at=h[:,13:18]
p=lambda s:1/(1+np.exp(-s/200.))           # expected score from centipawns
ok=abs(sc)<800
def err(pred,m): return np.mean((p(pred[m])-p(end[m]))**2)
c=np.where(stm==0,1.,-1.)
y=np.clip(end-sc,-300,300)
rng=np.random.default_rng(1)
def kern(i,j):
    same=(b[i][:,None]==b[j][None,:])
    X=f[i]@f[j].T*same
    cc=c[i][:,None]*c[j][None,:]
    return X*(1+cc)+4*cc+4          # weight changes, colour weight changes, offsets
out={};roots=np.unique(root)
def add(k,pred,m): out.setdefault(k,{})[r]=(np.sum((p(pred)-p(end[m]))**2),len(m))
# generic correction learned from OTHER trees (what ordinary training would already fix)
perm=rng.permutation(roots); folds=np.array_split(perm,5); gen=np.zeros(len(y))
D=np.c_[f,np.ones(len(f))]
for fo in folds:
    te=np.isin(root,fo); tr=~te&ok
    A=D[tr]; gen[te]=D[te]@np.linalg.solve(A.T@A+30*np.eye(A.shape[1]),A.T@y[tr])
for r in roots:
    m=np.where((root==r)&ok)[0]
    if len(m)<60: continue
    gs=rng.permutation(np.unique(grp[m])); 
    # balanced halves by branch
    cnt=np.array([np.sum(grp[m]==g) for g in gs]); half=np.cumsum(cnt)<=cnt.sum()/2
    tr=m[np.isin(grp[m],gs[half])]; te=m[~np.isin(grp[m],gs[half])]
    if len(tr)<20 or len(te)<20: continue
    add('0 network alone',sc[te],te)
    add('1 engine history as is',sc[te]+cor[te],te)
    add('2 generic fix from other trees',sc[te]+gen[te],te)
    o=np.sum(c[tr]*y[tr])/(len(tr)+10)
    add('3 one offset per tree',sc[te]+c[te]*o,te)
    for lam in (100,1000,5000):
        K=kern(tr,tr); w=np.linalg.solve(K+lam*np.eye(len(tr)),y[tr])
        add(f'4 network tuned to the tree, lam {lam}',sc[te]+kern(te,tr)@w,te)
        y2=y[tr]-cor[tr]; w=np.linalg.solve(K+lam*np.eye(len(tr)),y2)
        add(f'5 same, on top of engine history, lam {lam}',sc[te]+cor[te]+kern(te,tr)@w,te)
    # control: tuned to a DIFFERENT tree
    r2=roots[(np.where(roots==r)[0][0]+7)%len(roots)]; m2=np.where((root==r2)&ok)[0][:len(tr)]
    K=kern(m2,m2); w=np.linalg.solve(K+1000*np.eye(len(m2)),y[m2])
    add('6 control: tuned to another tree',sc[te]+kern(te,m2)@w,te)
base=out['0 network alone']; ks=list(base)
print('trees',len(ks),'positions',sum(base[r][1] for r in ks))
B=np.array([base[r] for r in ks])
idx=rng.integers(0,len(ks),(2000,len(ks)))
for k in sorted(out):
    V=np.array([out[k][r][0] for r in ks]); red=1-V.sum()/B[:,0].sum()
    bs=1-V[idx].sum(1)/B[idx,0].sum(1)
    print(f'{k:48s} mse {V.sum()/B[:,1].sum():.5f}  reduction {100*red:5.1f}%  [{100*np.quantile(bs,.025):.1f}, {100*np.quantile(bs,.975):.1f}]')
# doubt: does it rank the errors?
print('\nrisk by doubt (fifths): doubt, mean |search-static|, 90% quantile up, 90% quantile down')
q=np.argsort(doubt[ok]); e=(end-sc)[ok]
for part in np.array_split(q,5): print(f'{doubt[ok][part].mean():6.1f} {abs(e[part]).mean():6.1f} {np.quantile(e[part],.9):6.1f} {np.quantile(-e[part],.9):6.1f}')
print('\nscore movement by depth: mean |shift|, by lowest and highest fifth of doubt')
for k,d in enumerate((1,2,4,6,8)):
    g=ok&(at[:,k]<1500)&(abs(at[:,k])<1500); z=abs(at[g,k]-sc[g]); s=np.argsort(doubt[g]); n=len(s)//5
    print(d,int(g.sum()),f'{z.mean():.1f} {z[s[:n]].mean():.1f} {z[s[-n:]].mean():.1f}')
