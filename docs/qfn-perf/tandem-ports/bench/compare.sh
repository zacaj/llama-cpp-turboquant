#!/bin/bash
# compare.sh: llama (main build, qfn-strata) vs Strata (parallel 1), no drafting / MTP / Strata DFlash2.
# per arm: p50 (68K prompt, 600 tokens) then the no-thinking code and prose prompts (600 tokens), each x3, temp 0.8; bench.py medians
cd $(dirname $0)
B=$PWD
LBIN=/var/home/zacaj/bin/llama.cpp/build-rocm/bin/llama-server
ST=/var/home/zacaj/bin/Strata/terminal
wait_up(){ for i in $(seq 1 400); do curl -sf localhost:3019/health >/dev/null && return 0; sleep 3; done; return 1; }
bench(){ # label
  cd ~/bin/model-configs
  python3 bench.py run -n 1 --set temperature=0.8 --port 3019 --label warm $B/prompts/prose-nt.json >/dev/null 2>&1
  for p in p50 $B/prompts/code-nt.json $B/prompts/prose-nt.json; do
    mt=""; [[ $p == p50 ]] && mt="--max-tokens 600"
    echo "  $(basename $p .json): $(python3 bench.py run -n 3 $mt --set temperature=0.8 --port 3019 --label $1-$(basename $p .json) $p 2>&1 | grep -E 'Gen tok/s|Prompt tok/s|Draft accept    ' | sed -E 's/min .* median ([0-9.]+).*/\1/' | tr -s ' \n' ' ')"
  done
  cd $B
  echo "  vram used MiB: $(( $(cat /sys/class/drm/card0/device/mem_info_vram_used) / 1048576 ))"
}
llama(){ # label argsfile
  (env LLAMA_GDN_REPLAY=1 LLAMA_MOE_CACHE_CPU_THREADS=12 LLAMA_MOE_CACHE_CPU_PIN=8-19 LLAMA_SPEC_ADAPT=0.33 nohup xargs -0 -a $2 $LBIN --host 127.0.0.1 --port 3019 > logs/$1.log 2>&1 &)
  echo "== $1"; wait_up || { echo "  failed to start"; return; }
  bench $1
  pkill -x llama-server; for i in $(seq 1 30); do pgrep -x llama-server >/dev/null || break; sleep 1; done
}
strata(){ # label config
  (cd $ST; nohup .venv/bin/python serve/server.py --engine strata --config $B/$2 --port 3019 --host 127.0.0.1 > $B/logs/$1.log 2>&1 &)
  echo "== $1"; wait_up || { echo "  failed to start"; tail -5 logs/$1.log; }
  for i in $(seq 1 400); do curl -s localhost:3019/health | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("loaded") else 1)' 2>/dev/null && break; sleep 3; done
  bench $1
  for p in $(pgrep -f "$B/$2"); do kill $p; done; sleep 5
  for i in $(seq 1 60); do pgrep -f "strata-engine|$B/$2" >/dev/null || break; sleep 1; done
  pkill -f "$B/$2"; sleep 3
}
pgrep -x llama-server && exit 1
llama  cmp-llama-none  args-nospec
llama  cmp-llama-mtp   args-mtp68k
strata cmp-strata-none strata-p1-none.json
strata cmp-strata-mtp  strata-p1-mtp.json
strata cmp-strata-dfl2 strata-p1-dflash2.json
