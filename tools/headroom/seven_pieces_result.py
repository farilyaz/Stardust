import collections,json
opp={}
import csv
for k in ('50b','60b','75b','90b','100b'):
    for l in open(f'g_{k}.tsv'):
        x=l.split('\t');opp[k+'/'+x[0]]=x[1] if x[2]=='v5' else x[2]
T=collections.Counter();lost=gain=0;L=[];per=collections.Counter()
for l in open('tb7.tsv'):
    g,me,r,c,f=l.rstrip('\n').split('\t');r=float(r)
    v={'win':1,'loss':0,'draw':.5,'blessed-loss':.5,'cursed-win':.5}.get(c)
    if v is None: T['unsure '+c]+=1;continue
    if f.split()[1]!=me: v=1-v
    T['n']+=1
    if r<v: lost+=v-r;per['v5 spoiled']+=1;L.append((opp[g],c,v,r,f))
    if r>v: gain+=r-v;per['rival spoiled']+=1
print(T,per,'points v5 lost',lost,'points rivals gave',gain)
for x in L: print(x)
