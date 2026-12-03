#!/bin/bash
# prologue-mtp.sh: p-min 0 (fixed verify width) ms/round, base (zac-stock de8397853) vs gsched commits
# (async inputs + moe-cache off the pre-launch path), both --lazy-mode off; warm + N=3 code/prose per arm
cd $(dirname $0)
arm(){ # label bin env...
  (env "${@:3}" LLAMA_GDN_REPLAY=1 LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 nohup xargs -0 -a args-mtp68k-p0 $2 --lazy-mode off --host 127.0.0.1 --port 3019 > logs/PM-$1.log 2>&1 &)
  for i in $(seq 1 400); do curl -sf localhost:3019/health >/dev/null && break; sleep 3; done
  echo "== $1"; N=3 bash multiNT.sh $1 > /dev/null
  python3 msround.py logs/PM-$1.log
  pkill -x llama-server; for i in $(seq 1 30); do pgrep -x llama-server >/dev/null || break; sleep 1; done
}
BASE=/var/home/zacaj/bin/llama.cpp-gsched/build-base/bin/llama-server
NEW=/var/home/zacaj/bin/llama.cpp-gsched/build-rocm/bin/llama-server
for R in 1 2; do
arm r$R-base $BASE X=1
arm r$R-new  $NEW GGML_SCHED_ASYNC_INPUTS=1
done
