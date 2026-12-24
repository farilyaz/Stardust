import sys,numpy as np,torch
raw=np.memmap(sys.argv[1],dtype=np.uint8,mode='r').reshape(-1,32); d=np.array(raw[-100000:])
s=d[:,26:28].copy().view('<i2')[:,0]/400.; r=d[:,28]/2.
sg=lambda x:1/(1+np.exp(-x)); p=sg(s); t=.9*p+.1*r
print('score cp: median |s| %.0f, 90%% %.0f'%(np.median(abs(s))*400,np.quantile(abs(s),.9)*400))
print('constant guess          %.5f'%((t-t.mean())**2).mean())
print('knows the exact score   %.5f'%((t-p)**2).mean())
# best possible use of the exact score: expected result given it
q=np.quantile(p,np.linspace(0,1,51)[1:-1]); b=np.digitize(p,q); m=np.array([r[b==i].mean() for i in range(50)])
print('score + mean result     %.5f'%((.1*(r-m[b]))**2).mean(), '  <- nothing can do better')
# material only: 6 piece counts, own minus theirs
c=np.zeros((len(d),12))
for k in range(16):
    for v in (d[:,8+k]&15,d[:,8+k]>>4): 
        n=np.unpackbits(d[:,:8],axis=1).sum(1); 
occ=np.unpackbits(d[:,:8],axis=1).sum(1)
for j in range(32):
    v=(d[:,8+j//2]&15) if j%2==0 else (d[:,8+j//2]>>4); ok=j<occ; np.add.at(c,(np.nonzero(ok)[0],v[ok]),1)
X=torch.tensor(np.c_[c,np.ones(len(d))]/4,dtype=torch.float64); T=torch.tensor(t); w=torch.zeros(13,dtype=torch.float64,requires_grad=True)
o=torch.optim.LBFGS([w],max_iter=200)
def f():
    o.zero_grad(); l=1e4*((torch.sigmoid(X@w)-T)**2).mean(); l.backward(); return l
o.step(f); print('counting pieces         %.5f'%(f().item()/1e4))
d.tofile('held.bin')
