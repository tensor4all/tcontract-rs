import sys
live={}; best=None
def sz(s): return 24+32*s.count('MapAxis')   # size_of::<ScatterMap>() + Box<[MapAxis]> (32 B/axis)
for l in open(sys.argv[1]):
    if not l.startswith('PROBE'): continue
    f=l.rstrip('\n').split(' @ '); h=f[0].split()
    if h[1]=='NEW': live[int(h[2])]=f[1:4]
    else: live.pop(int(h[2]),None); continue
    held=sum(sz(x) for v in live.values() for x in v)
    seen={}
    for v in live.values():
        for x in v: seen[x]=sz(x)
    d=sum(seen.values())
    if best is None or held>best[0]: best=(held,d,len(live),max(x.count('MapAxis') for v in live.values() for x in v))
print('at max-held step: held B (a_m+c_m+d_m, 3 maps/plan)=%d  interned B=%d  saved=%d  live plans=%d  max axes in a map=%d'%(best[0],best[1],best[0]-best[1],best[2],best[3]))
