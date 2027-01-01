import numpy as np
P=[];M=[]
for fn in ('m1.bin','m2.bin'):
    a=np.fromfile(fn,dtype='<i4'); i=0
    while i+104<len(a):
        n=a[i+7]; e=i+104+6*n
        if e>len(a): break
        P.append(a[i:i+104]); mv=a[i+104:e].reshape(n,6); M.append(np.c_[np.full(n,len(P)-1),mv]); i=e
P=np.array(P);M=np.concatenate(M); h=P[:,:8]; f=P[:,8:].copy().view('<f4').astype(np.float32)
root=h[:,0]; sc=h[:,5].astype(float); beta=h[:,3]; dep=h[:,2]; doubt=h[:,6]; stack=h[:,1]
pi,to,fr,hist,aft,lab,chk=M.T; print('positions',len(P),'moves',len(M),'labelled',(lab<2**31-1).sum())
ro=root[pi]; rng=np.random.default_rng(0); R=rng.permutation(np.unique(root)); test=np.isin(ro,R[:len(R)//4]); tr=~test&(chk==0)
d=np.clip(aft-sc[pi],-400,400).astype(np.float32)      # how the move changes the score
F=np.c_[f,np.ones(len(f)),doubt/100].astype(np.float32)
mu=d[tr].mean(); 
def rows(ix,target,X,lam,nr=384):
    pred=np.zeros(len(d),np.float32); W=np.zeros((nr,X.shape[1]),np.float32)
    o=np.argsort(ix,kind='stable'); s=np.searchsorted(ix[o],np.arange(nr+1))
    for r in range(nr):
        k=o[s[r]:s[r+1]]; t=k[tr[k]]
        if len(t)<5: continue
        A=X[pi[t]].astype(np.float64); W[r]=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@target[t]); pred[k]=X[pi[k]]@W[r]
    return pred
one=np.ones((len(P),1),np.float32)
A=rows(to,d-mu,one,20); A=A+rows(fr,d-mu-A,one,20)
# a shared part that depends only on the position, then a part for each target and origin square
t=np.where(tr)[0]; X=F[pi[t]].astype(np.float64); w=np.linalg.solve(X.T@X+30*np.eye(X.shape[1]),X.T@d[t]); S=(F@w.astype(np.float32))[pi]
Q=S.copy()
qt=rows(to,d-Q,F,60); qf=rows(fr,d-Q-qt,F,60); qt=rows(to,d-Q-qf,F,60); qf=rows(fr,d-Q-qt,F,60); Q=Q+qt+qf
ev=test&(chk==0); v=np.var(d[ev])
r2=lambda p:1-np.mean((d[ev]-p[ev])**2)/v
rank=lambda p:None
print('how much of the change in the network score is explained:  constant per square',r2(mu+A).round(3),' position only',r2(S).round(3),' one look, all moves',r2(Q).round(3))
def within(p):   # inside one position: does it order the moves like the real scores do?
    c=[]; g=np.where(ev)[0]; b=np.split(g,np.where(np.diff(pi[g]))[0]+1)
    for k in b[::7]:
        if len(k)>5 and np.std(p[k])>0 and np.std(aft[k])>0: c.append(np.corrcoef(p[k],aft[k])[0,1])
    return np.mean(c)
print('agreement inside a position: squares',within(mu+A).round(3),'history',within(hist.astype(float)).round(3),'one look',within(Q).round(3))
# the decision: which quiet moves can be skipped, when 1% of skips are wrong?
L=lab<2**31-1; fail=np.zeros(len(P),bool)
best=np.full(len(P),-10**9); np.maximum.at(best,pi[L],lab[L]); fail=(best<beta)
g=test&L&(chk==0)&fail[pi]&(abs(beta[pi])<1200)
al=(beta[pi]-1).astype(float); good=(lab<=al)
print('\nmoves at nodes that fail low',g.sum(),'truly harmless',good[g].mean().round(4))
# fair combination: each signal gets its own logistic fit on training trees
gt=(~test)&L&(chk==0)&(abs(beta[pi])<1200)
hz=np.clip(hist/ (np.std(hist)+1),-4,4)
def feats(*c): 
    c=[np.clip(x,-800,800)/100 if np.max(abs(x))>20 else x for x in c]; return np.c_[tuple([np.ones(len(d))]+c+[np.maximum(0,x) for x in c]+[doubt[pi]/100])]
def fit(X):
    u=(lab>al)[gt].astype(float);A=X[gt];w=np.zeros(A.shape[1])
    for _ in range(15):
        q=1/(1+np.exp(-np.clip(A@w,-30,30)));H=(A.T*(q*(1-q)+1e-5))@A+np.eye(len(w));w+=np.linalg.solve(H,A.T@(u-q)-w)
    return X@w
base=sc[pi]-al
K={'position score only (futility)':fit(feats(base)),'+ move history (what engines do)':fit(feats(base,hz)),'+ one look at all moves':fit(feats(base,hz,base+Q)),
 'evaluating every move (costly)':fit(feats(base,hz,aft-al))}
def share(o,m,w):
    k=np.where(m)[0]; r=k[np.argsort(o[k],kind='stable')]; c=np.cumsum(~good[r])/np.arange(1,len(r)+1); j=np.where(c<=w)[0]; return (j.max()+1)/len(r) if len(j) else 0
al2=test&L&(chk==0)&(abs(beta[pi])<1200)
for k,o in K.items(): print(f'{k:36s} all nodes: skipped at 1% wrong {share(o,al2,.01):.3f}, at 2% {share(o,al2,.02):.3f}   fail-low nodes: at 0.2% {share(o,g,.002):.3f} 0.5% {share(o,g,.005):.3f}')
# ordering: where does the best move stand?
def first(o):
    k=np.where(test&L)[0]; top=[];t3=[]
    for b in np.split(k,np.where(np.diff(pi[k]))[0]+1):
        if len(b)<8: continue
        x=np.argsort(-o[b]); z=lab[b].max(); top.append(lab[b][x[0]]>=z-10); t3.append(lab[b][x[:3]].max()>=z-10)
    return np.mean(top).round(3),np.mean(t3).round(3)
print('\nbest quiet move (within 0.1 pawn) found first / in the first three')
for k,o in (('history',hist.astype(float)),('one look',Q.astype(float)),('history + one look',hz*60+Q),('evaluating every move',aft.astype(float))): print(f'{k:24s}',first(o))
