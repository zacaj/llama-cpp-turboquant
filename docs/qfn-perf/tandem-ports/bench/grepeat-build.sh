#!/bin/bash
# grepeat-build.sh NAME [ENV=..]... : one server (BUILD dir, default main build; ARGS file, default args-mtp68k), 6 greedy 300-token requests, md5 of each
cd $(dirname $0)
N=$1; shift
(nohup env "$@" LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 xargs -0 -a ${ARGS:-args-mtp68k} ${BUILD:-/var/home/zacaj/bin/llama.cpp/build-rocm}/bin/llama-server --host 127.0.0.1 --port 3019 > logs/gr-$N.log 2>&1 &)
for i in $(seq 1 150); do curl -s -m 2 http://127.0.0.1:3019/health | grep -q ok && break; pgrep -x llama-server >/dev/null || break; sleep 2; done
echo -n "$N:"
for r in 1 2 3 4 5 6; do
curl -s http://127.0.0.1:3019/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Write a 400 word story about a lighthouse keeper."}],"max_tokens":300,"reasoning_effort":"none","temperature":0}' | python3 -c "import json,sys,hashlib;d=json.load(sys.stdin);print(' '+hashlib.md5(d['choices'][0]['message']['content'].encode()).hexdigest()[:8],end='')" 2>/dev/null || echo -n " ERR"
done; echo
pkill -x llama-server; for i in $(seq 1 30); do pgrep -x llama-server >/dev/null || break; sleep 1; done
