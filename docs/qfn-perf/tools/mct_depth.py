#!/usr/bin/env python3
"""MCT1 trace: expert-set overlap between tokens of one verify window, by depth (token index in the ubatch).
usage: mct_depth.py trace.mct [min_k max_k]"""
import sys, struct, collections
import array
f = open(sys.argv[1], 'rb'); b = f.read()
p = 0
assert b[:4] == b'MCT1'; p = 4
nl, nu, ng = struct.unpack_from('<3I', b, p); p += 12
for _ in range(ng):
    dev, ne, nly = struct.unpack_from('<3I', b, p); p += 12 + 4*nly
    p += 8*2 + 8*3
    nt, = struct.unpack_from('<I', b, p); p += 4 + 8*nt
# per (layer) list of ubatches: arrays [k, nu]
recs = collections.defaultdict(list)
while p + 12 <= len(b):
    il, used, n = struct.unpack_from('<3i', b, p); p += 12
    if p + 4*n > len(b): break
    a = array.array('i'); a.frombytes(b[p:p+4*n]); p += 4*n
    recs[il].append([a[i:i+used] for i in range(0, n, used)] if n % used == 0 else None)
ks = collections.Counter(len(r) for v in recs.values() for r in v if r is not None)
print('layers', len(recs), 'k histogram', sorted(ks.items()))
lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (2, 8)
# overlap(depth d) vs token 0 and vs token d-1, over verify windows with k in [lo,hi]
acc = collections.defaultdict(lambda: [0, 0])
accp = collections.defaultdict(lambda: [0, 0])
# also: overlap with previous ubatch's last token (regular decode k=1 sequence)
acc1 = [0, 0]
for il, v in recs.items():
    prev = None
    for r in v:
        if r is None: continue
        k = len(r)
        if lo <= k <= hi:
            s0 = set(r[0].tolist())
            for d in range(1, k):
                sd = set(r[d].tolist()); sp = set(r[d-1].tolist())
                acc[d][0] += len(sd & s0); acc[d][1] += len(sd)
                accp[d][0] += len(sd & sp); accp[d][1] += len(sd)
        elif k == 1 and prev is not None and len(prev) == 1:
            acc1[0] += len(set(r[0].tolist()) & set(prev[0].tolist())); acc1[1] += len(r[0])
        prev = r
print('depth  overlap_with_token0  overlap_with_previous_token   (fraction of the 8 experts shared)')
for d in sorted(acc):
    print(d, '%.3f' % (acc[d][0]/acc[d][1]), '%.3f' % (accp[d][0]/accp[d][1]))
if acc1[1]: print('single-token consecutive (k=1) overlap %.3f' % (acc1[0]/acc1[1]))
