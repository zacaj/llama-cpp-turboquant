#!/bin/bash
# prof-prefill.sh TAG ARGSFILE [ENV=..]... : rocprofv3 over ONE cold 68K prefill.
# Prefill is the last unmeasured area (doc 05: llama 570-590 vs Strata 1690-1950 t/s). The questions
# are whether expert uploads overlap compute at all, and whether large ubatches bypass the cache.
# Traces land under ~/tmp (the model volume is tight and a prefill trace is large).
#
# PROMPT= picks the prompt; default is the 68K p50 so the result compares to the README's 570-590 t/s.
# For iteration prefer a 25K one (code-25k.json / prose-25k.json): the per-ubatch effects we are
# looking for show up the same at 10 ubatches as at 34, in a third of the time and trace size.
set -u
P=${PROMPT:-/var/home/zacaj/bin/model-configs/bench/prompts/p50.json}
OUTROOT=${OUTROOT:-/var/home/zacaj/tmp/prof-prefill}
T=/var/home/zacaj/bin/llama.cpp/docs/qfn-perf/tools
cd $(dirname $0)
TAG=$1; ARGS=$2; shift 2
OUT=$OUTROOT/$TAG; rm -rf $OUT; mkdir -p $OUT
pgrep -x llama-server >/dev/null && { echo "llama-server already running"; exit 1; }
(nohup env "$@" GGML_SCHED_ASYNC_INPUTS=1 LLAMA_GDN_REPLAY=1 LLAMA_ARG_LAZY_MODE=off \
    LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 \
    xargs -0 -a $ARGS timeout 3600 ~/opt/rocm/bin/rocprofv3 \
      --hip-runtime-trace --kernel-trace --memory-copy-trace -f csv -d $OUT -o run -- \
    /var/home/zacaj/bin/llama.cpp-gsched/build-rocm/bin/llama-server --host 127.0.0.1 --port 3019 \
    > $OUT/server.log 2>&1 &)
for i in $(seq 1 900); do grep -a -q -E "listening on|exiting due to|GGML_ASSERT|out of memory|error loading" $OUT/server.log && break; sleep 1; done
grep -a -E "listening on" $OUT/server.log >/dev/null || { tail -20 $OUT/server.log; pkill -INT -x llama-server; exit 1; }
# one cold prompt only: a second would be served from the prefix cache
python3 -I $T/prefill_window.py 3019 "$P" ${CHARS:-} > $OUT/window.txt; cat $OUT/window.txt
pkill -INT -x llama-server; for i in $(seq 1 300); do pgrep -x llama-server >/dev/null || break; sleep 1; done; sleep 3
read -r _ A B _ < $OUT/window.txt
echo "--- kernel summary"; python3 -I $T/kernel_summary.py $OUT $A $B
echo "--- decomposition"; python3 -I $T/decomp.py $OUT $A $B
echo "--- gpu gaps";      python3 -I $T/gaps2.py $OUT $A $B
