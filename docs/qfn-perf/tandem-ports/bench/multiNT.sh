#!/bin/bash
# multiNT.sh LABEL : warm-up, then N runs each of the no-thinking code and prose prompts at temp 0.8 (median tok/s, draft accept)
S=/var/home/zacaj/bin/llama.cpp/docs/qfn-perf/tandem-ports/bench
cd ~/bin/model-configs
python3 bench.py run -n 1 --set temperature=0.8 --port 3019 --label warm $S/prompts/prose-nt.json >/dev/null 2>&1
for p in $S/prompts/code-nt.json $S/prompts/prose-nt.json; do
  python3 bench.py run -n ${N:-4} --set temperature=0.8 --port 3019 --label $1-$(basename $p .json) $p 2>&1 \
    | grep -E "Gen tok/s|Draft accept    " | sed -E 's/min .* median ([0-9.]+).*/\1/' | tr -s ' \n' ' '
  echo " $(basename $p .json)"
done
