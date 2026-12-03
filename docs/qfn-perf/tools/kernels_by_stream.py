import csv,sys,collections
P=sys.argv[1]; A=int(sys.argv[2]); B=int(sys.argv[3])
st=collections.Counter(); sn=collections.Counter(); fam=collections.defaultdict(collections.Counter)
for r in csv.DictReader(open(f"{P}/run_kernel_trace.csv")):
    s=int(r['Start_Timestamp']); e=int(r['End_Timestamp'])
    if s>=A and e<=B:
        k=(r['Queue_Id'],r['Stream_Id']); st[k]+=(e-s)/1e6; sn[k]+=1
        n=r['Kernel_Name'].split('(')[0]
        n=n.replace('void ','')[:40]
        if 'mul_mat_vec_q' in n: n+=' '+r['Kernel_Name'].split('<')[1].split(',')[0][:20]+' ncols?'+r['Kernel_Name'].split(',')[1][:4] if '<' in r['Kernel_Name'] else ''
        fam[k][n]+=(e-s)/1e6
for k,v in st.most_common():
    print(k, f"{v:.0f} ms", sn[k], "kernels")
    for n,t in fam[k].most_common(8): print(f"     {t:6.0f} {n}")
