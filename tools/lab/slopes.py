"""slopes.py STEPS FILE...: from `stardust nudge` output, what each setting's step up is worth, in Elo
against the same step down, and a next centre: each setting moves by its step times z/3, at most 1."""
import sys, math, numpy as np
names=[l.split() for l in open(sys.argv[1]) if l.strip() and l[0]!='#']
rows=[l.split() for f in sys.argv[2:] for l in open(f)]; rows=[r for r in rows if len(r)==len(names)+1]
m=np.array(rows,float); y=m[:,0]/2-.5; X=m[:,1:]
C=np.linalg.inv(X.T@X); b=C@X.T@y; s=math.sqrt(((y-X@b)**2).sum()/(len(y)-len(b))); e=s*np.sqrt(np.diag(C)); z=b/e
k=4*400/math.log(10)
print(f"{2*len(y)} games; squared effects {(z**2).sum():.0f}, chance gives {len(z)} ± {math.sqrt(2*len(z)):.0f}")
for i in np.argsort(-abs(z)): print(f"{names[i][0]:12} ± {names[i][1]:<6} {k*b[i]:+6.1f} ± {1.96*k*e[i]:.1f}  z {z[i]:+.1f}")
print("MOVES",";".join(f"{n[0]}:{float(n[1])*max(-1,min(1,v/3)):+.5g}" for n,v in zip(names,z)))
