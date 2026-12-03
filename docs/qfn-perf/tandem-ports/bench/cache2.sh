#!/bin/bash
# cache.sh: value of expert-cache MiB: fixed-width (p-min 0) ms/round at 3 cache sizes, worktree build
cd $(dirname $0)
BIN=/var/home/zacaj/bin/llama.cpp-wt/build-rocm/bin/llama-server
arm(){ # label argsfile
  (env LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 nohup xargs -0 -a $2 $BIN --host 127.0.0.1 --port 3019 > logs/$1.log 2>&1 &)
  for i in $(seq 1 150); do curl -sf localhost:3019/health >/dev/null && break; pgrep -x llama-server >/dev/null || break; sleep 2; done
  echo "== $1"; curl -sf localhost:3019/health >/dev/null || { echo "   failed to start"; grep -a -iE "out of memory|error" logs/$1.log | head -3; return; }
  N=3 bash multiNT.sh $1; echo "   vram used MiB: $(( $(cat /sys/class/drm/card0/device/mem_info_vram_used) / 1048576 )) of 20464"
  pkill -x llama-server; for i in $(seq 1 30); do pgrep -x llama-server >/dev/null || break; sleep 1; done
  python3 msround.py logs/$1.log
  grep -a "hit rate" logs/$1.log | tail -1
}
for R in 1; do
for m in 11800 12200 12600; do arm h$R-c$m args-p0-c$m; done
done
