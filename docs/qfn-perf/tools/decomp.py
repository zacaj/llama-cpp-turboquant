# Decompose the window: GPU busy vs idle, and busy time by kernel family.
import csv,sys,collections
d,A,B=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
iv=[]; dur=collections.Counter(); cnt=collections.Counter()
with open(d+'/run_kernel_trace.csv') as f:
    for r in csv.DictReader(f):
        s,e=int(r['Start_Timestamp']),int(r['End_Timestamp'])
        if s<A or e>B: continue
        iv.append((s,e)); n=r['Kernel_Name'].split('(')[0][:58]
        dur[n]+=e-s; cnt[n]+=1
iv.sort(); busy=0; ce=-1
for s,e in iv:
    if s>ce: busy+=e-s; ce=e
    elif e>ce: busy+=e-ce; ce=e
wall=B-A
print(f'window {wall/1e6:.1f} ms, {len(iv)} kernels')
print(f'GPU busy {busy/1e6:.1f} ms ({100*busy/wall:.1f}%), idle {(wall-busy)/1e6:.1f} ms')
print(f'serial kernel time (sum of durations) {sum(dur.values())/1e6:.1f} ms')
print('\n-- top kernels by total time')
for k,v in dur.most_common(16): print(f'{v/1e6:8.1f} ms  {cnt[k]:7d}x  {v/cnt[k]/1000:6.2f} us  {k}')
