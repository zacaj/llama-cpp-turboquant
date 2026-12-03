# prefill_window.py PORT [PROMPT.json] [CHAR_BUDGET] : send ONE cold prompt, print the prefill window.
#
# Prefill, unlike decode, is only honest the first time: both engines reuse a cached common prefix,
# so a second run of the same prompt measures nothing. A unique nonce is prepended, which makes the
# whole KV unreusable and forces a full prefill. That also means one sample per server start --
# prefill cannot be averaged over repeats the way the decode window is.
#
# CHAR_BUDGET trims the flattened conversation to roughly that many characters (~2.6 chars/token on
# this tokenizer with code-heavy content), so prompt size is dialable. ~25k chars ~= 9.4k tokens.
# For iteration prefer a small budget: the per-ubatch effects are identical at 5 ubatches and at 34.
#
# NOTE: a request log's content is a list of typed blocks -- text, thinking, tool_use, tool_result.
# Keeping only `text` drops most of the conversation (in p50: 15k of 125k chars), so every block's
# text is flattened here. `tools` is not sent; bench.py does send it, which is why bench.py's token
# count for the same file is much higher than this script's.
import json, sys, time, urllib.request

port = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else '/var/home/zacaj/bin/model-configs/bench/prompts/p50.json'
budget = int(sys.argv[3]) if len(sys.argv) > 3 else 0
d = json.load(open(path))


def text_of(content):
    """Flatten every block type to text, not just type == 'text'."""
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


msgs = []
if d.get('system'):
    msgs.append({'role': 'system', 'content': text_of(d['system'])})
for m in d['messages']:
    c = text_of(m['content'])
    if c.strip():
        msgs.append({'role': m['role'], 'content': c})

if budget:   # trim oldest-first, keeping the last message whole
    while sum(len(m['content']) for m in msgs) > budget and len(msgs) > 2:
        msgs.pop(1 if msgs[0]['role'] == 'system' else 0)
    tot = sum(len(m['content']) for m in msgs)
    if tot > budget:
        last = msgs[-1]
        last['content'] = last['content'][-(budget - (tot - len(last['content']))):]

if msgs[-1]['role'] != 'user':
    msgs.append({'role': 'user', 'content': 'Summarise the above in one sentence.'})

nonce = f'[cold-{time.time_ns()}]\n'
first = next(m for m in msgs if m['role'] != 'system')
first['content'] = nonce + first['content']

print('sending', len(msgs), 'messages,',
      sum(len(m['content']) for m in msgs), 'chars', file=sys.stderr)
body = json.dumps({'messages': msgs, 'max_tokens': 1, 'temperature': 0,
                   'reasoning_effort': 'none'}).encode()
req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=body,
                             headers={'Content-Type': 'application/json'})
a = time.monotonic_ns()
t = json.load(urllib.request.urlopen(req))['timings']
b = time.monotonic_ns()
keep = ('prompt_n', 'prompt_ms', 'prompt_per_second', 'predicted_n', 'predicted_ms')
print('WINDOW', a, b, {k: round(t[k], 2) for k in keep if isinstance(t.get(k), (int, float))})
