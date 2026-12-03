# gaps2.py OUT T0 T1 [DIVISOR LABEL] : GPU idle-gap histogram over kernels AND memory copies.
#
# The point of the size buckets: 2-4 us gaps are the per-dispatch floor (a hardware property, see
# 00-STATE), while gaps > 16 us are host-side and a different problem. Lumping them hides which one
# you are looking at. Pass DIVISOR (e.g. a round or pass count) to get a per-unit figure.
#
# Deciles are printed for the bands above 16 us because those are the ones that can be startup
# artifacts rather than steady-state costs; a flat profile across deciles 2-10 means it recurs.
import csv, sys

d, A, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
div = float(sys.argv[4]) if len(sys.argv) > 4 else 0
label = sys.argv[5] if len(sys.argv) > 5 else 'unit'

iv = []
for fn in ('run_kernel_trace.csv', 'run_memory_copy_trace.csv'):
    try:
        f = open(d + '/' + fn)
    except FileNotFoundError:
        continue
    for r in csv.DictReader(f):
        s, e = int(r['Start_Timestamp']), int(r['End_Timestamp'])
        if A <= s and e <= B:
            iv.append((s, e))
iv.sort()
gaps = []
ce = iv[0][1]
for s, e in iv[1:]:
    if s > ce:
        gaps.append((s - ce, ce))
    ce = max(ce, e)
tot = sum(g for g, _ in gaps)
wall = B - A
extra = f', {tot/1e6/div:.2f} ms/{label}' if div else ''
print(f'{len(gaps)} gaps, {tot/1e6:.1f} ms idle of {wall/1e6:.1f} ms wall ({100*tot/wall:.1f}%){extra}')

for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 64), (64, 256), (256, 1 << 30)):
    sel = [(g, t) for g, t in gaps if lo * 1000 <= g < hi * 1000]
    s = sum(g for g, _ in sel)
    line = f'  {lo:5d}-{hi if hi < (1<<30) else 0:<7d} us : {len(sel):7d} gaps  {s/1e6:8.1f} ms  ({100*s/tot if tot else 0:4.1f}%)'
    if div:
        line += f'  {s/1e6/div:6.2f} ms/{label}'
    if lo >= 16 and sel:   # steady-state check
        dec = [0.0] * 10
        for g, t in sel:
            dec[min(9, int(10 * (t - A) / wall))] += g / 1e6
        line += '  deciles: ' + ' '.join(f'{x:.0f}' for x in dec)
    print(line)

gaps.sort(reverse=True)
print('largest 12 gaps (us):', [round(g / 1000, 1) for g, _ in gaps[:12]])
