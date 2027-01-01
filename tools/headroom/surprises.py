import collections,json,statistics as st
G=collections.OrderedDict()
for k in ('50b','60b','75b','90b','100b'):
    for l in open(f'g_{k}.tsv'):
        g,w,b,res,fen,sc,mv=l.rstrip('\n').split('\t')
        G.setdefault((k,g),dict(w=w,b=b,res=res,p=[]))['p'].append((fen,sc,mv))
print('games',len(G))
men=lambda f:sum(c.isalpha() for c in f.split()[0])
val={'1-0':1,'0-1':0,'1/2-1/2':.5}
need=[];reach=collections.Counter()
for key,g in G.items():
    me='w' if g['w']=='v5' else 'b'
    seen=set()
    for f,s,m in g['p']:
        n=men(f)
        for lim in (7,6,5):
            if n<=lim and lim not in seen and f.split()[2]=='-':
                seen.add(lim);reach[lim]+=1;need.append((key[0]+'/'+key[1],lim,f,me,val[g['res']] if me=='w' else 1-val[g['res']]))
print('games reaching',reach)
json.dump(need,open('need.json','w'))
# surprises: how v5's own score moves between two of its turns (White's view in the file)
def num(s):
    s=s.strip('{}')
    try: return float(s)
    except: return None
out=collections.defaultdict(list)
for key,g in G.items():
    me='w' if g['w']=='v5' else 'b'; sg=1 if me=='w' else -1; opp=g['b'] if me=='w' else g['w']
    a=[(num(s)) for f,s,m in g['p'] if f.split()[1]==me and m!='end']; a=[x*sg for x in a if x is not None]
    b=[(num(s)) for f,s,m in g['p'] if f.split()[1]!=me and m!='end']; b=[x*sg for x in b if x is not None]
    r=val[g['res']]; r=r if me=='w' else 1-r
    drop=sum(1 for x,y in zip(a,a[1:]) if x<3 and x>-3 and y-x<=-.4); rise=sum(1 for x,y in zip(a,a[1:]) if -3<x<3 and y-x>=.4)
    dis=[(x,y) for x,y in zip(a,b) if abs(x-y)>=.5 and abs(x)<2.5]
    out[opp].append((len(a),drop,rise,len(dis),r,dis))
T=[x for v in out.values() for x in v]
print('opponent games score% | per 100 moves of v5: bad surprises, good surprises, disagreements >=0.5')
for o,v in sorted(out.items(),key=lambda t:st.mean(x[4] for x in t[1])):
    n=sum(x[0] for x in v);print(f'{o:16s}{len(v):4d} {100*st.mean(x[4] for x in v):5.1f} | {100*sum(x[1] for x in v)/n:.2f} {100*sum(x[2] for x in v)/n:.2f} {100*sum(x[3] for x in v)/n:.1f}')
n=sum(x[0] for x in T);print('all',n,'moves; bad surprises',sum(x[1] for x in T),'good',sum(x[2] for x in T))
