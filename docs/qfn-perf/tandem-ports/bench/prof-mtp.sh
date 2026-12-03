#!/bin/bash
# prof-mtp.sh TAG ARGSFILE [ENV=..]... : rocprofv3 over a 150-token MTP decode window of the gsched build,
# then the kernel census and GPU idle-gap histogram for that window. Both arms must use the same env, since
# acceptance swings dominate anything else (doc 11).
set -u
SP=/tmp/claude-1000/-var-home-zacaj-bin-Strata/bc1f0de9-7640-4eda-97b8-1fce7ff6f464/scratchpad
T=/var/home/zacaj/bin/llama.cpp/docs/qfn-perf/tools
cd $(dirname $0)
TAG=$1; ARGS=$2; shift 2
OUT=$SP/prof-$TAG; rm -rf $OUT; mkdir -p $OUT
pgrep -x llama-server >/dev/null && { echo "llama-server already running"; exit 1; }
(nohup env "$@" GGML_SCHED_ASYNC_INPUTS=1 LLAMA_GDN_REPLAY=1 LLAMA_ARG_LAZY_MODE=off \
    LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 \
    xargs -0 -a $ARGS timeout 2400 ~/opt/rocm/bin/rocprofv3 \
      --hip-runtime-trace --kernel-trace --memory-copy-trace -f csv -d $OUT -o run -- \
    /var/home/zacaj/bin/llama.cpp-gsched/build-rocm/bin/llama-server --host 127.0.0.1 --port 3019 \
    > $OUT/server.log 2>&1 &)
for i in $(seq 1 600); do grep -a -q -E "listening on|exiting due to|GGML_ASSERT|out of memory|error loading" $OUT/server.log && break; sleep 1; done
grep -a -E "listening on" $OUT/server.log >/dev/null || { tail -20 $OUT/server.log; pkill -INT -x llama-server; exit 1; }
python3 -I $T/decode_window.py 3019 > $OUT/window.txt; cat $OUT/window.txt
pkill -INT -x llama-server; for i in $(seq 1 180); do pgrep -x llama-server >/dev/null || break; sleep 1; done; sleep 3
read -r _ A B _ < $OUT/window.txt
echo "--- kernel summary"; python3 -I $T/kernel_summary.py $OUT $A $B
echo "--- gpu gaps";       python3 -I $T/gpu_gaps.py $OUT $A $B
