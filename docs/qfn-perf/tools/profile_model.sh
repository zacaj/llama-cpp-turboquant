#!/bin/bash
# profmodel.sh TAG HOST_GGUF : profile a 150-token single-token decode of a fully-GPU llama-server run
set -u
SP=/tmp/claude-1000/-var-home-zacaj-bin-Strata/bc1f0de9-7640-4eda-97b8-1fce7ff6f464/scratchpad
TAG=$1; GGUF=$2
OUT=$SP/prof-$TAG; rm -rf $OUT; mkdir -p $OUT
pgrep -x llama-server >/dev/null && { echo "llama-server already running"; exit 1; }
cd ~/bin/model-configs
python3 mcfg.py resolve "$GGUF" --format json 2>/dev/null | python3 -I -c "
import json,sys
m={'/models/':'/var/mnt/S980-A/','/models2/':'/media/zacaj/2508_Backup_2/'}
a=json.load(sys.stdin); o=[]; i=0
drop_val={'--slot-save-path','--ctx-size','--parallel','-c','-np'}
while i<len(a):
    x=a[i]
    if x in drop_val: i+=2; continue
    if x.startswith('--spec-'):
        i+= 2 if i+1<len(a) and not a[i+1].startswith('-') else 1; continue
    for k,v in m.items():
        if x.startswith(k): x=v+x[len(k):]
    o.append(x); i+=1
o+=['--ctx-size','8192','--parallel','1']
if '-m' in o: o[o.index('-m')+1]=sys.argv[2]
open(sys.argv[1],'w').write('\0'.join(o))
print(' '.join(o))" $OUT/args "$GGUF"
cd $OUT
nohup xargs -0 -a args timeout 1200 ~/opt/rocm/bin/rocprofv3 --hip-runtime-trace --kernel-trace --memory-copy-trace -f csv -d $OUT -o run -- \
    /var/home/zacaj/bin/llama.cpp/build-rocm/bin/llama-server --host 127.0.0.1 --port 3019 > $OUT/server.log 2>&1 &
for i in $(seq 1 400); do grep -a -q -E "listening on|exiting due to|GGML_ASSERT|out of memory|error loading" $OUT/server.log && break; sleep 1; done
grep -a -E "listening on" $OUT/server.log >/dev/null || { tail -20 $OUT/server.log; pkill -INT -x llama-server; exit 1; }
python3 -I $SP/req.py 3019 > $OUT/window.txt; cat $OUT/window.txt
pkill -INT -x llama-server; for i in $(seq 1 120); do pgrep -x llama-server >/dev/null || break; sleep 1; done; sleep 3
