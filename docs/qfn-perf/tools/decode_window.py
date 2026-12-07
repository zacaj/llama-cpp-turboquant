import json,time,urllib.request,sys
port=sys.argv[1]
def go(n):
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=json.dumps({"messages":[{"role":"user","content":"Write a 400 word story about a lighthouse keeper."}],"max_tokens":n,"reasoning_effort":"none","temperature":0}).encode(),headers={'Content-Type':'application/json'})
    a=time.monotonic_ns(); t=json.load(urllib.request.urlopen(req))['timings']; b=time.monotonic_ns()
    return a,b,t
go(100)
a,b,t=go(150)
print("WINDOW",a,b,{k:round(t[k],2) for k in t if isinstance(t[k],(int,float)) and k in('predicted_per_second','predicted_ms','predicted_n','prompt_ms','prompt_n','draft_n','draft_n_accepted')})
print('MOE', t.get('moe_cache'))
