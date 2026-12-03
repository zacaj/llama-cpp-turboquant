import csv,sys,collections
P=sys.argv[1]; A=int(sys.argv[2]); B=int(sys.argv[3])
iv=[]
for f in ('run_kernel_trace.csv','run_memory_copy_trace.csv'):
    for r in csv.DictReader(open(f"{P}/{f}")):
        s=int(r['Start_Timestamp']); e=int(r['End_Timestamp'])
        if s>=A and e<=B: iv.append((s,e))
iv.sort(); m=[]
for s,e in iv:
    if m and s<=m[-1][1]: m[-1][1]=max(m[-1][1],e)
    else: m.append([s,e])
gaps=[m[i+1][0]-m[i][1] for i in range(len(m)-1)]
bins=[(0,10e3),(10e3,50e3),(50e3,200e3),(200e3,1e6),(1e6,5e6),(5e6,1e12)]
for lo,hi in bins:
    g=[x for x in gaps if lo<=x<hi]; print(f"gap {lo/1e3:>6.0f}-{hi/1e3:<8.0f}us n={len(g):6d} total={sum(g)/1e6:7.0f} ms")
# per thread API time
th=collections.Counter(); thn=collections.Counter(); sy=collections.Counter()
for r in csv.DictReader(open(f"{P}/run_hip_api_trace.csv")):
    s=int(r['Start_Timestamp']); e=int(r['End_Timestamp'])
    if s>=A and e<=B:
        t=r['Thread_Id']; th[t]+=(e-s); thn[t]+=1
        if r['Function']=='hipStreamSynchronize': sy[t]+=(e-s)
W=B-A
for t,v in th.most_common(5): print(f"thread {t}: api {v/1e6:.0f} ms ({thn[t]} calls), sync {sy[t]/1e6:.0f} ms, outside-api {(W-v)/1e6:.0f} ms")
