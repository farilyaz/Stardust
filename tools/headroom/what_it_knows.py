import numpy as np
src=open('router.py').read().split("sq=lambda")[0].replace("int(sys.argv[1]) if len(sys.argv)>1 else 0","0"); exec(src)
doubt=np.concatenate([h[:,9] for h in [H]]).astype(float); quiet=H[:,12]; beta=H[:,5]; d14=H[:,15].astype(float); d2=H[:,14].astype(float)
def auc(s,y):
    o=np.argsort(s,kind='stable');r=np.empty(len(s));r[o]=np.arange(1,len(s)+1);n=y.sum();return (r[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def fit(X,y):
    A=X[tr].astype(np.float64);m=A.mean(0);s=A.std(0)+1e-6;f=lambda Q:np.c_[(Q-m)/s,np.ones(len(Q))];A=f(X[tr]);b=np.zeros(A.shape[1])
    for _ in range(8):
        p=1/(1+np.exp(-np.clip(A@b,-30,30)));g=A.T@(y[tr]-p)-20*b;Hs=(A.T*(p*(1-p)+1e-5))@A+20*np.eye(len(b));b+=np.linalg.solve(Hs,g)
    return f(X[te])@b
cheap=np.c_[doubt,np.log1p(doubt),sc,abs(sc),stack]
for name,y in (('search will move the score by 0.8 pawn or more',abs(tg-sc)>=80),('search will find it better by 0.5',tg-sc>=50),('search will find it worse by 0.5',sc-tg>=50),('best move is a capture',quiet==0)):
    y=y.astype(int); print(f'{name:48s} happens {y.mean():.2f}  from doubt and score {auc(fit(cheap,y),y[te]):.3f}  from the whole layer {auc(fit(np.c_[cheap,Z],y),y[te]):.3f}')
