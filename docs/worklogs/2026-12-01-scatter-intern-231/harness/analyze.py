import sys,collections
live={}; peak={'a':0,'c':0,'d':0,'acd':0,'all':0,'plans':0}; hist=collections.Counter(); ev=0
tot=collections.defaultdict(set)
for l in open(sys.argv[1]):
    if not l.startswith('PROBE'): continue
    f=l.rstrip('\n').split(' @ ')
    h=f[0].split()
    if h[1]=='NEW':
        i=int(h[2]); live[i]=(f[1],f[2],f[3],f[4],int(f[5]),int(f[6]),int(f[7]))
        for k,x in zip('acd',live[i][:3]): tot[k].add(x)
        tot['all'].add(live[i][:4])
    else:
        live.pop(int(h[2]),None); ev+=1; continue
    d={k:len({v[j] for v in live.values()}) for k,j in (('a',0),('c',1),('d',2))}
    d['acd']=len({v[:3] for v in live.values()}); d['all']=len({v[:4] for v in live.values()}); d['plans']=len(live)
    for k in d: peak[k]=max(peak[k],d[k])
    hist[(d['a'],d['c'],d['d'])]+=1
print('drops',ev,'peak-live',peak)
print('sequence-wide distinct',{k:len(v) for k,v in tot.items()})
# axes-per-map and size
import re
def nax(s): return s.count('MapAxis')
mx=max((nax(v[0]),nax(v[1]),nax(v[2])) for v in live.values()) if live else None
print('max axes in a/c/d (final live)',mx)
print('final live plans',len(live))
