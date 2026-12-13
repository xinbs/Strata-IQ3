"""Smoke tests for a local IQ3 server. Tools are schemas only and are never executed."""
import json
import time
import hashlib
import urllib.request

from bench_api import MODEL, URL


def check(task, prompt, expected, tool=False):
    body = dict(model=MODEL, messages=[dict(role='user', content=prompt)], max_tokens=512,
                reasoning_effort='low', temperature=0, seed=42)
    if tool:
        body['tools'] = [{'type': 'function', 'function': {'name': 'lookup', 'description': 'Look up one ID',
                         'parameters': {'type': 'object', 'properties': {'id': {'type': 'integer'}},
                                        'required': ['id']}}}]
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as response:
        out = json.load(response)
    seconds = time.perf_counter() - start
    choice = out['choices'][0]
    msg = choice['message']
    if tool:
        calls = [c['function'] for c in msg.get('tool_calls', [])]
        ok = len(calls) == 1 and calls[0]['name'] == 'lookup' and json.loads(calls[0]['arguments']) == expected
        answer = calls
    else:
        answer = (msg.get('content') or '').strip()
        ok = answer == expected
    print(json.dumps(dict(task=task, passed=ok, seconds=round(seconds,3), finish=choice['finish_reason'],
                          usage=out['usage']['completion_tokens'],
                          answer_hash=hashlib.sha256(json.dumps(answer, sort_keys=True).encode()).hexdigest())), flush=True)
    return ok


if __name__ == '__main__':
    tests = [
        ('arithmetic', 'Compute 137 * 29. Return only the integer, without commas.', '3973'),
        ('python', 'What is printed by this Python code? Reply with just the output.\nprint(sum(i*i for i in range(8) if i%2))', '84'),
        ('tool', 'Call lookup once for ID 714. Return only the tool call.', {'id': 714}, True),
        ('retrieval', ''.join(f'item_{i:03} is {i * 31 + 7}.\n' for i in range(400))
         + 'Return the value of item_213. Reply only with its digits.', '6610')
    ]
    results = [check(*test) for test in tests]
    raise SystemExit(0 if all(results) else 1)
