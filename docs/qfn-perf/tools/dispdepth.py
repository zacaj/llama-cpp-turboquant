# dispatch-level critical path + k-stream list schedule, from LLAMA_GRAPH_STRUCT (GRAPH/node/FUSE records).
# Dependencies are forwarded through non-dispatched nodes (views), or the DAG falls apart.
import sys
blocks=[]; cur=None
for line in open(sys.argv[1]):
    if line.startswith('GRAPH'): cur={'n':int(line.split()[1]),'nodes':[],'fuse':[]}; blocks.append(cur); continue
    p=line.rstrip('\n').split('\t')
    if p[0]=='FUSE': cur['fuse'].append((int(p[1]),int(p[2])))
    else: cur['nodes'].append((p[1],p[2],[int(x) for x in p[3:] if x!='-1']))
b=max(blocks,key=lambda b:b['n']); nodes=b['nodes']; n=b['n']; fuse=b['fuse']; G=len(fuse)
grp=[-1]*n
for g,(i,skip) in enumerate(fuse):
    for k in range(i,min(i+skip+1,n)): grp[k]=g
# groups a node's data comes from, forwarding through nodes that never dispatch
fwd=[None]*n
def srcgroups(i):
    if fwd[i] is None:
        s=set()
        for x in nodes[i][2]:
            if x>=i: continue
            if grp[x]>=0: s.add(grp[x])
            else: s|=srcgroups(x)
        fwd[i]=s
    return fwd[i]
sys.setrecursionlimit(100000)
deps=[set() for _ in range(G)]
for i in range(n):
    if grp[i]<0: continue
    deps[grp[i]] |= {g for g in srcgroups(i) if g!=grp[i]}
depth=[0]*G
for g in range(G): depth[g]=1+max([depth[d] for d in deps[g] if d<g] or [0])
print(f'{n} graph nodes -> {G} dispatches; critical-path depth {max(depth)}')
LAT,THR=1.79,0.94
def sched(k):
    fin=[0.0]*G; st=[0.0]*k
    for g in range(G):
        dep=max([fin[d] for d in deps[g] if d<g] or [0.0])
        j=min(range(k),key=lambda j:st[j]); s=max(dep+LAT,st[j]); fin[g]=s+THR; st[j]=fin[g]
    return max(fin)
s1=sched(1)
for k in (1,2,3,4,8,64):
    t=sched(k); print(f'{k:3d} stream(s): {t/1000:6.2f} ms'+('   (serial, today)' if k==1 else f'   saved {(s1-t)/1000:5.2f} ms'))
