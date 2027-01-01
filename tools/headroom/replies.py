src=open('replies_last_layer.py').read()
pre,rest=src.split("one=np.ones((len(P),1),np.float32)")
pre=pre.replace("P=np.array(P);","P=np.array(P);",1).replace("pi,to,fr,hist,aft,lab,chk=M.T","pi,to,fr,hist,aft,lab,bits=M.T; chk=bits&1; fb=bits>>1&1; tb=bits>>2&1")
pre=pre.replace("if e>len(a): break","if e>len(a) or len(P)-base0>=cap: break").replace("a=np.fromfile(fn,dtype='<i4'); i=0","a=np.fromfile(fn,dtype='<i4'); i=0; base0=len(P); cap=10**9")
exec(pre)
n0=len(P); w=[]
import os
sizes=[]
# positions are written in step with the wide file, file by file
cnt1=sum(1 for _ in ())
m1=np.fromfile('m1.bin.wide',np.uint8); m2=np.fromfile('m2.bin.wide',np.uint8); Wd=len(m1)+len(m2); PW=Wd//n0
assert PW*n0==Wd,(Wd,n0); X0=np.concatenate([m1,m2]).reshape(n0,PW); print('wide layer',PW)
trp=~np.isin(root,R[:len(R)//4])
S0=X0[np.where(trp)[0][::4]].astype(np.float32)/127; mean=S0.mean(0); C=(S0-mean).T@(S0-mean)/len(S0); ev_,V=np.linalg.eigh(C)
RK=int(os.environ.get('RK','192')); V=V[:,-RK:].astype(np.float32); print('share kept',(ev_[-RK:].sum()/ev_.sum()).round(3))
Z=np.zeros((n0,RK),np.float32)
for i in range(0,n0,20000): Z[i:i+20000]=(X0[i:i+20000].astype(np.float32)/127-mean)@V
Z/=Z[trp].std(0).mean()
F=np.c_[Z,f/ (f.std(0)+.1)*.3,np.ones(n0),doubt/100].astype(np.float32)
del X0,S0
one=np.ones((len(P),1),np.float32)
fact=(to//64)*4+fb*2+tb     # cheap facts every engine knows: is it attacked by something cheaper?
A=rows(fact,d-mu,one,20,24); A=A+rows(to,d-mu-A,one,20); A=A+rows(fr,d-mu-A,one,20)
t=np.where(tr)[0][::3]; G=np.zeros((F.shape[1],)*2); H=np.zeros(F.shape[1])
for i in range(0,len(t),200000): X=F[pi[t[i:i+200000]]].astype(np.float64); G+=X.T@X; H+=X.T@d[t[i:i+200000]]
S=(F@np.linalg.solve(G+30*np.eye(len(H)),H).astype(np.float32))[pi]
Q=S.copy(); LAM=float(os.environ.get('LAM','300'))
Q+=rows(fact,d-Q,F,LAM,24)
for _ in range(2): Q+=rows(to,d-Q,F,LAM); Q+=rows(fr,d-Q,F,LAM)
body=rest.split("ev=test&(chk==0)")[1]; body="ev=test&(chk==0)"+body
body=body.replace("fit(feats(base,hz))","fit(feats(base,hz,base+mu+A))").replace("feats(base,hz,base+Q)","feats(base,hz,base+mu+A,base+Q)").replace("+ move history (what engines do)","+ history and threats (engines)")
body=body.replace("(('history',hist.astype(float)),","(('history',hist.astype(float)),('history + threats',hz*30+A),").replace("hz*60+Q","hz*30+Q")
body=body.replace("   fail-low nodes: at 0.2% {share(o,g,.002):.3f} 0.5% {share(o,g,.005):.3f}","")
exec(body)
