"""read.py PLAN FILE...: the effect of every switch in Elo, from `stardust mix` output."""
import sys, math, numpy as np
names=[l.split() for l in open(sys.argv[1]) if l.strip() and l[0]!='#']
rows=[l.split() for f in sys.argv[2:] for l in open(f)]; rows=[r for r in rows if len(r)==len(names)+1]
m=np.array(rows,float); y=m[:,0]/2-.5; X=m[:,1:]
C=np.linalg.inv(X.T@X+1e-9*np.eye(X.shape[1])); b=C@X.T@y; s=math.sqrt(((y-X@b)**2).sum()/max(1,len(y)-len(b))); e=s*np.sqrt(np.diag(C))
k=4*400/math.log(10)
print(f"{2*len(y)} games, pair spread {s:.3f}")
z=b/e
for i in np.argsort(-b): print(f"{names[i][0]:12} {names[i][1]:>4} -> {names[i][2]:<4} {k*b[i]:+6.1f} ± {1.96*k*e[i]:.1f}  {'**' if abs(z[i])>3 else '*' if abs(z[i])>2 else ''}")
print(f"squared effects add up to {(z**2).sum():.0f}; chance gives {len(z)} ± {math.sqrt(2*len(z)):.0f}")
