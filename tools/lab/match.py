import sys,math
r=[float(l.split()[0]) for f in sys.argv[1:] for l in open(f) if l.strip()]; n=len(r); m=sum(r)/n/2; s=math.sqrt(sum((x/2-m)**2 for x in r)/(n-1)/n)
e=lambda p:-400*math.log10(1/p-1)
print(f"{2*n} games, {100*m:.1f}%: {e(m):+.1f} Elo, 95% from {e(m-1.96*s):+.1f} to {e(m+1.96*s):+.1f}")
