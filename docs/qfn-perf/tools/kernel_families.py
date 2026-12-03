import csv,sys,re,collections,os
SP=sys.argv[1]
runs=[('QFN','prof-llama','llama-window.txt'),('A3B-TQP','prof-a3b-tqp','prof-a3b-tqp/window.txt'),
      ('Inkling2','prof-inkling','prof-inkling/window.txt'),('Q38-27B','prof-q38-27b','prof-q38-27b/window.txt')]
def fam(k):
    if k.startswith('mul_mat_vec_q'): return 'matvec quant (mmvq)'
    if k.startswith('mul_mat_q') or k.startswith('mul_mat_f'): return 'matmul (mmq/mmf)'
    if k.startswith('mul_mat_vec_f'): return 'matvec bf16/f32 (mmvf)'
    if k.startswith('quantize_q8_1') or k.startswith('quantize_mmq'): return 'quantize_q8_1'
    if 'rms_norm' in k or k.startswith('norm_f32') or 'l2_norm' in k: return 'norms'
    if k.startswith(('unary','k_bin_bcast','scale_f32','cpy_','concat','fill_kernel','k_get_rows','k_set_rows','add_id','softcap','clamp')) or 'set_rows' in k: return 'elementwise/copy/rows'
    if 'topk_moe' in k or 'moe_weighted' in k or 'argsort' in k or 'top_k' in k: return 'moe routing/topk'
    if 'flash_attn' in k or 'rope' in k or 'soft_max' in k: return 'attention+rope'
    if 'dsv4_hc' in k: return 'QFN hyper-conn'
    if any(s in k for s in ('gated_delta','ssm_conv','ssm_scan','fwht','lightning','rwkv','gla')): return 'linear-attn/GDN/indexer'
    if 'rocclr' in k: return 'runtime copies'
    return 'other'
res={}; names={}
for tag,d,w in runs:
    W=open(f"{SP}/{w}").read().split(); i=W.index('WINDOW'); A,B=int(W[i+1]),int(W[i+2])
    c=collections.Counter(); t=collections.Counter(); nm=collections.Counter(); ts=[]
    for r in csv.DictReader(open(f"{SP}/{d}/run_kernel_trace.csv")):
        s=int(r['Start_Timestamp']); e=int(r['End_Timestamp'])
        if s>=A and e<=B:
            k=re.split(r'[<(]',re.sub(r'^void ','',r['Kernel_Name']))[0]
            f=fam(k); c[f]+=1; t[f]+=(e-s)/1e3; nm[k]+=1; ts.append((s,e))
    ts.sort(); gap=0
    for a,b in zip(ts,ts[1:]):
        g=b[0]-a[1]
        if 0<g<10000: gap+=g
    res[tag]=(c,t,(B-A)/150/1e6,gap/150/1e6); names[tag]=nm
fams=sorted({f for c,_,_,_ in res.values() for f in c}, key=lambda f:-res['QFN'][0][f])
print(f"{'kernels/token':28s}"+''.join(f"{tg:>12s}" for tg in res))
for f in fams: print(f"{f:28s}"+''.join(f"{res[tg][0][f]/150:12.0f}" for tg in res))
print(f"{'TOTAL kernels/token':28s}"+''.join(f"{sum(res[tg][0].values())/150:12.0f}" for tg in res))
print(f"{'ms/token wall (profiled)':28s}"+''.join(f"{res[tg][2]:12.1f}" for tg in res))
print(f"{'ms/token kernel time':28s}"+''.join(f"{sum(res[tg][1].values())/150/1e3:12.1f}" for tg in res))
print(f"{'ms/token gaps<10us':28s}"+''.join(f"{res[tg][3]:12.1f}" for tg in res))
for tg in res:
    if tg=='QFN': continue
    print(f"\n{tg} top kernels/token:", ', '.join(f"{k} {n/150:.0f}" for k,n in names[tg].most_common(16)))
