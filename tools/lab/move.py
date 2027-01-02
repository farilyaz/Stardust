"""move.py MOVES: adds "name:+x;..." to the defaults in src/fresh/search.rs; prints the old values."""
import re,sys
p='src/fresh/search.rs'; t=open(p).read(); old=[]
for part in sys.argv[1].split(';'):
    n,d=part.split(':'); m=re.search(rf'^    {n} = (-?[\d.]+);',t,re.M); v=float(m[1]); old.append(f"{n}={v:g}")
    t=t[:m.start(1)]+repr(float(f"{v+float(d):.4g}"))+t[m.end(1):]
open(p,'w').write(t); print(",".join(old))
