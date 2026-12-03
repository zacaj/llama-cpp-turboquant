# msround.py LOG...: per 600-token request (paired by task id, warm-up first): ms per verify round = eval_ms * mean_len / n_tokens
import re,sys
for f in sys.argv[1:]:
    t=open(f,errors='replace').read()
    ev={k:(float(e),int(n)) for k,e,n in re.findall(r'task (\d+) \|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens',t)}
    ml={k:float(m) for k,m in re.findall(r'task (\d+) \| draft acceptance.*?mean len =\s+([\d.]+)',t)}
    r=[ev[k][0]*ml[k]/ev[k][1] for k in sorted(ev,key=int) if k in ml and ev[k][1]==600]
    print(f"{f.split('/')[-1]:20s} warm {r[0] if r else 0:5.1f} | code {' '.join(f'{x:5.1f}' for x in r[1:4])} | prose {' '.join(f'{x:5.1f}' for x in r[4:])}")
