#!/bin/bash
# draftwidth.sh: sweep --spec-draft-n-max / --spec-draft-p-min. Dispatch overhead is per ROUND, so more accepted
# tokens per round amortizes it; the limit is the acceptance curve and the wider verify's compute (doc 11).
cd $(dirname $0)
BIN=/var/home/zacaj/bin/llama.cpp-gsched/build-rocm/bin/llama-server
mkargs(){ # nmax pmin out
  python3 - "$@" <<'EOF'
import sys
nmax,pmin,out=sys.argv[1],sys.argv[2],sys.argv[3]
a=open('args-mtp68k','rb').read().split(b'\0')
for i,x in enumerate(a):
    if x==b'--spec-draft-n-max': a[i+1]=nmax.encode()
    if x==b'--spec-draft-p-min': a[i+1]=pmin.encode()
open(out,'wb').write(b'\0'.join(a))
EOF
}
arm(){ # nmax pmin
  mkargs $1 $2 /tmp/dw.args
  (nohup env LLAMA_Q8_1_PRODUCER_ROWS=8 GGML_SCHED_ASYNC_INPUTS=1 LLAMA_GDN_REPLAY=1 LLAMA_ARG_LAZY_MODE=off \
     LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 \
     xargs -0 -a /tmp/dw.args $BIN --host 127.0.0.1 --port 3019 > logs/DW-$1-$2.log 2>&1 &)
  for i in $(seq 1 400); do curl -sf localhost:3019/health >/dev/null && break; pgrep -x llama-server >/dev/null || break; sleep 3; done
  echo "== n-max=$1 p-min=$2"; N=3 bash multiNT.sh dw-$1-$2
  pkill -x llama-server; for i in $(seq 1 40); do pgrep -x llama-server >/dev/null || break; sleep 1; done
}
arm 4 0.5      # today
arm 6 0.3
arm 8 0.2
arm 8 0.5
