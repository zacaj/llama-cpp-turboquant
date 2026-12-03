# prefix_reuse.py PORT [PROMPT.json] [CHAR_BUDGET] : measure cold prefill AND prompt-cache reuse.
#
# Cold prefill speed alone is a misleading score for anything that touches checkpoint placement,
# because the cheapest way to make a cold prefill fast is to stop creating checkpoints -- which costs
# 55x on an appended turn (docs/qfn-perf/05: 240 ms -> 13,192 ms with --ctx-checkpoints 0). This sends
# three requests against one server and reports all three:
#
#   1. cold        a nonce-prefixed conversation, so nothing is reusable
#   2. extension   the same conversation plus one short user turn   -> should reuse ~everything
#   3. divergence  the same conversation with an early message edited -> partial reuse
#
# prompt_n is the number of tokens actually reprocessed, so reuse% = 1 - prompt_n/cold_prompt_n.
import json, sys, time, urllib.request


def text_of(content):
    """Flatten every block type to text, not just type == 'text'. Same rule as prefill_window.py,
    duplicated because importing that module would fire its request at import time."""
    if isinstance(content, str):
        return content
    out = []
    for b in content if isinstance(content, list) else [content]:
        if not isinstance(b, dict):
            out.append(str(b)); continue
        t = b.get('type')
        if t in ('text', 'thinking'):
            out.append(b.get(t) or b.get('text') or '')
        elif t == 'tool_use':
            out.append(f"[tool {b.get('name')}] " + json.dumps(b.get('input'))[:4000])
        elif t == 'tool_result':
            out.append('[result] ' + text_of(b.get('content') or ''))
    return '\n'.join(out)


port = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else '/var/home/zacaj/bin/model-configs/bench/prompts/p50.json'
budget = int(sys.argv[3]) if len(sys.argv) > 3 else 0
d = json.load(open(path))

msgs = []
if d.get('system'):
    msgs.append({'role': 'system', 'content': text_of(d['system'])})
for m in d['messages']:
    c = text_of(m['content'])
    if c.strip():
        msgs.append({'role': m['role'], 'content': c})

if budget:
    while sum(len(m['content']) for m in msgs) > budget and len(msgs) > 2:
        msgs.pop(1 if msgs[0]['role'] == 'system' else 0)
    tot = sum(len(m['content']) for m in msgs)
    if tot > budget:
        last = msgs[-1]
        last['content'] = last['content'][-(budget - (tot - len(last['content']))):]

if msgs[-1]['role'] != 'user':
    msgs.append({'role': 'user', 'content': 'Summarise the above in one sentence.'})

# make the whole conversation unreusable, so run 1 is a true cold prefill
nonce = f'[cold-{time.time_ns()}]\n'
first = next(m for m in msgs if m['role'] != 'system')
first['content'] = nonce + first['content']


def send(ms, label):
    body = json.dumps({'messages': ms, 'max_tokens': 1, 'temperature': 0,
                       'reasoning_effort': 'none'}).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    t = json.load(urllib.request.urlopen(req))['timings']
    print(f'  {label:28s} prompt_n={t["prompt_n"]:7d}  prompt_ms={t["prompt_ms"]:10.1f}'
          f'  {t.get("prompt_per_second") or 0:8.1f} t/s', flush=True)
    return t


cold = send(msgs, '1. cold')

ext = msgs + [{'role': 'user', 'content': 'And in one more sentence?'}]
e = send(ext, '2. extension (append)')

div = [dict(m) for m in msgs]
i = 1 if div[0]['role'] == 'system' else 0
div[i]['content'] = div[i]['content'] + '\n[edited early]'
v = send(div, '3. divergence (early edit)')

# An early edit is a worst case by construction - almost nothing before it is reusable either way, so
# it barely probes checkpoint granularity. A late edit is the case that coarser checkpoints actually
# cost: reuse stops at the last checkpoint at or before the edit, so widening the checkpoint spacing
# shows up here and nowhere else.
late = [dict(m) for m in msgs]
j = max(1, int(len(late) * 0.75))
late[j]['content'] = late[j]['content'] + '\n[edited late]'
w = send(late, f'4. divergence (edit msg {j}/{len(late)})')

n = cold['prompt_n'] or 1
print(f'  -> extension reused {100*(1 - e["prompt_n"]/n):.1f}% ;'
      f' early-edit reused {100*(1 - v["prompt_n"]/n):.1f}% ;'
      f' late-edit reused {100*(1 - w["prompt_n"]/n):.1f}%', flush=True)
