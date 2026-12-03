# What sits ON the dispatch critical path, and which adjacent dispatch pairs are fusable.
# A pair (p -> c) is fusable-in-principle when c's only dispatch dep is p AND p feeds only c:
# then one kernel can do both without changing the DAG's shape elsewhere.
import sys, collections
blocks=[]; cur=None
for line in open(sys.argv[1]):
    if line.startswith('GRAPH'): cur={'n':int(line.split()[1]),'nodes':[],'fuse':[]}; blocks.append(cur); continue
    p=line.rstrip('\n').split('\t')
    if p[0]=='FUSE': cur['fuse'].append((int(p[1]),int(p[2])))
    else: cur['nodes'].append((p[1],p[2],[int(x) for x in p[3:] if x!='-1']))
b=max(blocks,key=lambda x:x['n']); nodes=b['nodes']; n=b['n']; fuse=b['fuse']; G=len(fuse)
grp=[-1]*n; gops=[[] for _ in range(G)]
for g,(i,skip) in enumerate(fuse):
    for k in range(i,min(i+skip+1,n)):
        grp[k]=g; gops[g].append(nodes[k][0])
fwd=[None]*n
sys.setrecursionlimit(100000)
def srcgroups(i):
    if fwd[i] is None:
        s=set()
        for x in nodes[i][2]:
            if x>=i: continue
            if grp[x]>=0: s.add(grp[x])
            else: s|=srcgroups(x)
        fwd[i]=s
    return fwd[i]
deps=[set() for _ in range(G)]
for i in range(n):
    if grp[i]>=0: deps[grp[i]] |= {g for g in srcgroups(i) if g!=grp[i]}
deps=[{d for d in s if d<g} for g,s in enumerate(deps)]
users=collections.defaultdict(set)
for g,s in enumerate(deps):
    for d in s: users[d].add(g)
label=lambda g:'+'.join(gops[g]) or '?'
# critical path
depth=[0]*G; pred=[-1]*G
for g in range(G):
    if deps[g]:
        pred[g]=max(deps[g],key=lambda d:depth[d]); depth[g]=1+depth[pred[g]]
end=max(range(G),key=lambda g:depth[g]); path=[]
while end>=0: path.append(end); end=pred[end]
path.reverse()
print(f'{n} nodes -> {G} dispatches; critical path {len(path)} dispatches')
print('\n-- dispatches ON the critical path, by kind')
for k,c in collections.Counter(label(g) for g in path).most_common(14): print(f'{c:5d}  {k}')
print('\n-- adjacent pairs ON the critical path where fusing removes a level')
cand=collections.Counter()
for a,c in zip(path,path[1:]):
    if deps[c]=={a} and users[a]=={c}: cand[f'{label(a)} -> {label(c)}']+=1
tot=sum(cand.values())
for k,v in cand.most_common(18): print(f'{v:5d}  {k}')
print(f'\n{tot} of {len(path)-1} critical-path edges are strictly fusable (producer feeds only consumer)')
