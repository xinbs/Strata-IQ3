"""Short local screen. Requests override sampling only for reproducibility."""
import hashlib
import json
import sys
import time
import urllib.request

URL = 'http://127.0.0.1:8080'
MODEL = 'qwen3.8-flash-next-iq3_s'
PROMPTS = [
    'Write a Python function to find the longest substring without repeated characters. Include detailed tests.',
    'Write a TypeScript LRU cache using Map. Include a clear explanation and at least five tests.',
    'Explain why hot air balloons rise in two hundred words. Include a concrete example with calculations.'
]


def request(index, frac):
    data = dict(model=MODEL, messages=[dict(role='user', content=PROMPTS[index])],
                temperature=0, seed=42, max_tokens=128, reasoning_effort='low', strata_checkpoint=False)
    if frac is not None:
        data['strata_tune'] = dict(pcie_frac=frac)
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(data).encode(),
                                {'Content-Type': 'application/json'})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=100) as res:
        r = json.load(res)
    elapsed = time.perf_counter() - t
    choice = r['choices'][0]
    m = choice['message']
    assert m.get('content') or m.get('reasoning_content')
    out = json.dumps([choice['finish_reason'],m], sort_keys=True).encode()
    print(json.dumps(dict(prompt=index, share=frac, seconds=round(elapsed,3),
                          tokens=r['usage']['completion_tokens'], digest=hashlib.sha256(out).hexdigest())), flush=True)


if __name__ == '__main__':
    with urllib.request.urlopen(URL + '/health', timeout=4) as res:
        h = json.load(res)
    assert h['model'] == MODEL and h['max_context'] == 262144
    cases = [None if a == 'auto' else float(a) for a in sys.argv[1:]] or [None]
    for j in range(len(cases)):
        for i in range(len(PROMPTS)):
            request(i, cases[(i+j) % len(cases)])
