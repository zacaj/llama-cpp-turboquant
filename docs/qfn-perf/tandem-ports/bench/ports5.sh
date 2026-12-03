#!/bin/bash
# ports5.sh: p-min 0 (fixed verify width), per arm one server: warm + N=3 code/prose; ms/round from the log
cd $(dirname $0)
BIN=/var/home/zacaj/bin/llama.cpp-wt/build-rocm/bin/llama-server
arm(){ # label env...
  (env "${@:2}" LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 nohup xargs -0 -a args-mtp68k-p0 $BIN --host 127.0.0.1 --port 3019 > P5-$1.log 2>&1 &)
  for i in $(seq 1 150); do curl -sf localhost:3019/health >/dev/null && break; sleep 2; done
  echo "== $1"; N=3 bash multiNT.sh $1
  python3 msround.py P5-$1.log
  grep -a -c "failed" P5-$1.log | sed 's/^/   failures: /'
  pkill -x llama-server; for i in $(seq 1 30); do pgrep -x llama-server >/dev/null || break; sleep 1; done
}
for R in 1 2; do
arm f$R-base X=1
arm f$R-defer LLAMA_MTP_DEFER=1
arm f$R-all GGML_SCHED_BATCH_INPUTS=3 LLAMA_MTP_DEFER=1 GGML_CUDA_SPIN=1
done
