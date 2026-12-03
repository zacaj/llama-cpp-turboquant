#!/bin/bash
# chain.sh: device-side MTP draft chain (doc 10 phase A) on gsched, chain off vs on (per-step graph slots + GPU tok_embd)
# per arm: p-min 0 ms/round (fixed width) and real p-min tok/s; warm + N=3 code/prose each, two rounds
cd $(dirname $0)
BIN=/var/home/zacaj/bin/llama.cpp-gsched/build-rocm/bin/llama-server
arm(){ # label argsfile env...
  (env "${@:3}" GGML_SCHED_ASYNC_INPUTS=1 LLAMA_GDN_REPLAY=1 LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 nohup xargs -0 -a $2 $BIN --lazy-mode off --host 127.0.0.1 --port 3019 > logs/CH-$1.log 2>&1 &)
  for i in $(seq 1 400); do curl -sf localhost:3019/health >/dev/null && break; sleep 3; done
  echo "== $1"; N=3 bash multiNT.sh $1
  [ "$2" = args-mtp68k-p0 ] && python3 msround.py logs/CH-$1.log
  pkill -x llama-server; for i in $(seq 1 30); do pgrep -x llama-server >/dev/null || break; sleep 1; done
}
ON="LLAMA_MTP_CHAIN=1 LLAMA_GRAPH_SLOTS_MTP=1 LLAMA_MTP_GPU_EMBD=1"
for R in 1 2; do
arm r$R-p0-off args-mtp68k-p0 X=1
arm r$R-p0-on  args-mtp68k-p0 $ON
arm r$R-off    args-mtp68k    X=1
arm r$R-on     args-mtp68k    $ON
done
