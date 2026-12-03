import csv,sys,collections
P=sys.argv[1]; A=int(sys.argv[2]); B=int(sys.argv[3])
W=(B-A)/1e6
def rows(f):
    for r in csv.DictReader(open(f"{P}/{f}")):
        s=int(r['Start_Timestamp']); e=int(r['End_Timestamp'])
        if s>=A and e<=B: yield r,s,e
def busy(iv):
    iv.sort(); t=0; cs=ce=None
    for s,e in iv:
        if ce is None or s>ce:
            if ce is not None: t+=ce-cs
            cs,ce=s,e
        else: ce=max(ce,e)
    if ce is not None: t+=ce-cs
    return t/1e6
print(f"window {W:.0f} ms")
k=list(rows('run_kernel_trace.csv'))
iv=[(s,e) for _,s,e in k]
print(f"kernels {len(k)}  sum {sum(e-s for s,e in iv)/1e6:.0f} ms  gpu-busy(union) {busy(iv):.0f} ms")
by=collections.Counter(); bn=collections.Counter()
for r,s,e in k: n=r['Kernel_Name'].split('(')[0][:70]; by[n]+=(e-s)/1e6; bn[n]+=1
for n,t in by.most_common(14): print(f"  {t:7.0f} ms {bn[n]:6d}x  {n}")
m=list(rows('run_memory_copy_trace.csv'))
d=collections.Counter(); dn=collections.Counter()
for r,s,e in m: d[r['Direction']]+=(e-s)/1e6; dn[r['Direction']]+=1
print("memcpy:",{x:(dn[x],round(d[x])) for x in d}, "busy", round(busy([(s,e) for _,s,e in m])))
print("gpu kernels+copies busy", round(busy(iv+[(s,e) for _,s,e in m])))
h=collections.Counter(); hn=collections.Counter()
for r,s,e in rows('run_hip_api_trace.csv'): h[r['Function']]+=(e-s)/1e6; hn[r['Function']]+=1
for n,t in h.most_common(12): print(f"  api {t:7.0f} ms {hn[n]:7d}x {n}")
