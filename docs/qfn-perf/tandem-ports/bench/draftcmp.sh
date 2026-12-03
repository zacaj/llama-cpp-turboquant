#!/bin/bash
# draftcmp.sh: Strata's own MTP draft timing (STRATA_DRAFT_TIMING=1, in-graph cuda events) + per-stage GPU profile
# (STRATA_MTP_PROFILE=1), for comparison with llama's ~1.05 ms per chained draft step (doc 10 phase A).
cd $(dirname $0)
B=$PWD
EL=$B/logs/strata-mtp.engine.log
: > $EL
(cd /var/home/zacaj/bin/Strata/terminal; STRATA_DRAFT_TIMING=1 STRATA_MTP_PROFILE=1 nohup .venv/bin/python serve/server.py \
   --engine strata --config $B/strata-p1-mtp.json --port 3019 --host 127.0.0.1 > $B/logs/sprof-mtp.log 2>&1 &)
for i in $(seq 1 300); do curl -s -m 3 localhost:3019/health | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("loaded") else 1)' 2>/dev/null && break; sleep 3; done
cd ~/bin/model-configs
for r in 1 2; do
  python3 bench.py run -n 1 --max-tokens 1200 --set temperature=0.8 --port 3019 --label dcmp-$r $B/prompts/code-nt.json 2>&1 | grep -E "Gen tok/s  |Draft accept    "
done
cd $B
grep -E "draft timing|mtp profile" $EL | tail -8
pkill -f "strata-p1-mtp.json"; sleep 6; pkill -f "terminal/engine/strata"; sleep 3
