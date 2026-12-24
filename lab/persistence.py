# Is the network wrong in the same way k plies later? An oracle's opinion now, carried forward.
import math
sg=lambda x:1/(1+math.exp(-max(-30,min(30,x/400))))
L=[l.rstrip('\n').split('|') for l in open('pp.txt')]; E=[int(l.split()[0]) for l in open('pe.txt')]
P=[]
for (f,s,r,m),e in zip(L,E):
    p=f.split(); w=p[1]=='w'; ply=2*int(p[5])+(not w)
    P.append((ply,int(s)*.35,e if w else -e,r))   # White's view
print(len(P),'consecutive same-game share',sum(P[i+1][0]>P[i][0] and P[i+1][0]-P[i][0]<20 for i in range(len(P)-1))/len(P))
from collections import defaultdict
D=defaultdict(list); g=0; games=[[]]
for i,x in enumerate(P):
    if i and not (0<x[0]-P[i-1][0]<30 and x[3]==P[i-1][3]): games.append([])
    games[-1].append(x)
print(len(games),'games')
for G in games:
    for i in range(len(G)):
        for j in range(i+1,min(i+25,len(G))):
            k=G[j][0]-G[i][0]
            if k<=16 and max(abs(G[i][1]),abs(G[j][1]),abs(G[i][2]),abs(G[j][2]))<400: D[k].append((G[i],G[j]))
for k in sorted(D):
    q=D[k]
    if len(q)<500: continue
    a=[x[1]-x[2] for x,y in q]; b=[y[1]-y[2] for x,y in q]; n=len(q); ma,mb=sum(a)/n,sum(b)/n
    c=sum((x-ma)*(y-mb) for x,y in zip(a,b)); va=sum((x-ma)**2 for x in a); vb=sum((y-mb)**2 for y in b)
    r=c/math.sqrt(va*vb); w=c/va
    base=sum((sg(y[2])-sg(y[1]))**2 for x,y in q)/n; new=sum((sg(y[2]+w*(x[1]-x[2]))-sg(y[1]))**2 for x,y in q)/n
    print(f'{k:2} plies later  n {n:6}  correlation of errors {r:.2f}  weight {w:.2f}  error {base:.5f} -> {new:.5f} ({100*(new/base-1):+.0f}%)')
