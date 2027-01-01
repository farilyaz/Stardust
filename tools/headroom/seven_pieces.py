import json,time,urllib.request,urllib.parse
need=[x for x in json.load(open('need.json')) if x[1]==7]
out=open('tb7.tsv','w')
for g,lim,f,me,r in need:
    for t in range(4):
        try:
            q=urllib.request.Request('https://tablebase.lichess.ovh/standard?fen='+urllib.parse.quote(f.replace(' ','_'),safe='/_-'),headers={'User-Agent':'chess-endgame-check'})
            c=json.load(urllib.request.urlopen(q,timeout=20))['category'];break
        except Exception as e:
            c='error';time.sleep(20 if '429' in str(e) else 3)
    out.write(f'{g}\t{me}\t{r}\t{c}\t{f}\n');out.flush();time.sleep(.35)
