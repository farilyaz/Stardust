# Same little experts, two ways to choose between them: by piece count (today) or by a learned router.
import numpy as np,sys
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
W=[];H=[]
for k in (0,1):
    a=np.fromfile(f'w{k}.bin',dtype='<i4');i=0;h=[]
    while i+19<=len(a):
        n=a[i+18]
        if i+19+n>len(a): break
        h.append(a[i:i+19]); i+=19+n
    w=np.fromfile(f'w{k}.bin.wide',np.uint8); m=min(len(h),len(w)//(len(w)//len(h))); PW=round(len(w)/len(h)/256)*256 or len(w)//len(h)
    m=min(len(h),len(w)//PW); H.append(np.array(h[:m])); W.append(w[:m*PW].reshape(m,PW))
H=np.concatenate(H);W=np.concatenate(W); print('positions',len(H),'wide',W.shape[1],'trees',len(np.unique(H[:,0])))
root,stack,sc,tg=H[:,0],H[:,1],H[:,8].astype(float),H[:,10].astype(float)
ok=(abs(sc)<900)&(abs(tg)<900); H,W,root,stack,sc,tg=[x[ok] for x in (H,W,root,stack,sc,tg)]
R=rng.permutation(np.unique(root)); te=np.isin(root,R[:len(R)//4]); tr=~te
X=W.astype(np.float32)/127; mu=X[tr].mean(0); C=(X[tr]-mu).T@(X[tr]-mu)/tr.sum(); ev,V=np.linalg.eigh(C); Z=((X-mu)@V[:,-96:]).astype(np.float32); Z/=Z[tr].std(0).mean()
sq=lambda v:np.tanh(v/400.)
y=sq(tg).astype(np.float32)
base=np.mean((sq(sc)[te]-y[te])**2); print('v5 itself: error',base.round(5))
def train(K,mode,ep=14,hid=12,lam=1e-4,seed=0):
    r=np.random.default_rng(seed); D=Z.shape[1]; P={}
    P['A']=r.normal(0,.5/np.sqrt(D),(K,D,hid));P['a']=np.zeros((K,hid));P['B']=r.normal(0,.3/np.sqrt(hid),(K,hid));P['b']=np.zeros(K);P['L']=np.zeros((K,D))
    P['G']=r.normal(0,.05,(D,K));P['g']=np.zeros(K)
    P={k:v.astype(np.float32) for k,v in P.items()};M={k:np.zeros_like(v) for k,v in P.items()};S={k:np.zeros_like(v) for k,v in P.items()}
    n0=stack*K//(stack.max()+1); T=np.where(tr)[0]; t=0; steps=ep*(len(T)//256)
    def fwd(ix,full):
        z=Z[ix]; h=np.maximum(0,np.einsum('bd,kdh->bkh',z,P['A'])+P['a']); o=np.einsum('bkh,kh->bk',h,P['B'])+z@P['L'].T+P['b']
        if mode=='count': q=np.eye(K,dtype=np.float32)[n0[ix]]
        else:
            l=z@P['G']+P['g']; l-=l.max(1,keepdims=True); q=np.exp(l); q/=q.sum(1,keepdims=True)
        return z,h,o,q
    for e in range(ep):
        r.shuffle(T)
        for s in range(0,len(T)-255,256):
            ix=T[s:s+256]; z,h,o,q=fwd(ix,1); err=(o-y[ix][:,None]); n=len(ix)
            if mode=='count': post=q
            else:                                   # each expert answers for what it is chosen for
                l=np.log(q+1e-9)-err**2/(2*.15**2); l-=l.max(1,keepdims=True); post=np.exp(l); post/=post.sum(1,keepdims=True)
            go=post*err/n; gh=go[:,:,None]*P['B'][None]*(h>0)
            g={'B':np.einsum('bk,bkh->kh',go,h),'b':go.sum(0),'L':go.T@z,'A':np.einsum('bkh,bd->kdh',gh,z),'a':gh.sum(0)}
            if mode!='count': d=(q-post)/n*.02; g['G']=z.T@d; g['g']=d.sum(0)
            t+=1; lr=3e-3*(.5+.5*np.cos(np.pi*t/steps))+1e-5
            for k,v in g.items():
                v=v+lam*P[k]; M[k]=.9*M[k]+.1*v; S[k]=.999*S[k]+.001*v*v
                P[k]-=lr*(M[k]/(1-.9**t))/(np.sqrt(S[k]/(1-.999**t))+1e-8)
    ix=np.where(te)[0]; z,h,o,q=fwd(ix,0); c=q.argmax(1); hard=o[np.arange(len(ix)),c]; soft=(o*q).sum(1); orac=((o-y[ix][:,None])**2).min(1)
    use=np.bincount(c,minlength=K)/len(c)
    return np.mean((hard-y[ix])**2),np.mean((soft-y[ix])**2),orac.mean(),use.max()
for K,mode in ((1,'count'),(4,'count'),(4,'learned'),(8,'count'),(8,'learned')):
    v=np.array([train(K,mode,seed=s) for s in range(2)]).mean(0); print(f'{K} experts, chosen by {mode:8s} error {v[0]:.5f}  blended {v[1]:.5f}  best-of-all {v[2]:.5f}  largest share {v[3]:.2f}',flush=True)
