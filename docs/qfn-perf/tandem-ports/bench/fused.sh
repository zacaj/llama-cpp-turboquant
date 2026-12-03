#!/bin/bash
# replay.sh: GDN replay A/B at fixed width (p-min 0): base 11000, replay 11000, replay 11400 (same VRAM as base 11000)
cd $(dirname $0)
BIN=/var/home/zacaj/bin/llama.cpp-wt/build-rocm/bin/llama-server
arm(){ # label argsfile env...
  (env "${@:3}" LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 nohup xargs -0 -a $2 $BIN --host 127.0.0.1 --port 3019 > logs/$1.log 2>&1 &)
  for i in $(seq 1 150); do curl -sf localhost:3019/health >/dev/null && break; pgrep -x llama-server >/dev/null || break; sleep 2; done
  echo "== $1"; curl -sf localhost:3019/health >/dev/null || { echo "   failed to start"; grep -a -iE "out of memory|error" logs/$1.log | head -3; return; }
  N=3 bash multiNT.sh $1; echo "   vram used MiB: $(( $(cat /sys/class/drm/card0/device/mem_info_vram_used) / 1048576 ))"
  pkill -x llama-server; for i in $(seq 1 30); do pgrep -x llama-server >/dev/null || break; sleep 1; done
  python3 msround.py logs/$1.log
  grep -a "hit rate" logs/$1.log | tail -1 | grep -oE "hit rate = [0-9.]+%"
}
for R in 1 2; do
arm f$R-base   args-p0-c11000 X=1
arm f$R-fus    args-p0-c11000 LLAMA_GDN_REPLAY=1
arm f$R-fus114 args-p0-c11400 LLAMA_GDN_REPLAY=1
done
