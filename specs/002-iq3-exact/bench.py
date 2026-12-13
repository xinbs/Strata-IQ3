"""Replay self-contained High tasks against a local Strata service. Never execute model output."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

MODEL = 'qwen3.8-flash-next-iq3_s'
TASKS = {
    'arithmetic': ('Compute 137 * 29. Return only the integer, without commas.', '3973'),
    'python': ('What is printed by this Python code? Reply with just the output.\n'
               'print(sum(i*i for i in range(8) if i%2))', '84'),
    'tool': ('Call lookup once for ID 714. Return only the tool call.', {'id': 714}),
    'retrieval': (''.join(f'item_{i:03} is {i * 31 + 7}.\n' for i in range(400))
                  + 'Return the value of item_213. Reply only with its digits.', '6610'),
    'report': ('Rows in order (user, build, elapsed_ms, completed): '
               'u1 A 180 yes; u2 B 400 yes; u1 A 80 no; u2 A 390 yes; u4 B 140 yes; '
               'u4 A 90 yes; u2 B 500 no; u1 A 210 yes. '
               'Use completed rows only. For each build compute count, number of unique users, '
               'and median elapsed_ms. Return only JSON with A and B each mapped to '
               '[count, unique_users, median_ms]. No Markdown.', {'A': [4, 3, 195], 'B': [2, 2, 270]}),
}
TOOL = {'type': 'function', 'function': {'name': 'lookup', 'description': 'Look up one ID',
        'parameters': {'type': 'object', 'properties': {'id': {'type': 'integer'}}, 'required': ['id']}}}
SVG = ('An SVG bicycle has its crank center at (385,380). The right pedal starts at (407,380). '
       'The foot animation makes one complete clockwise revolution in 960 ms. Right now the '
       'crank rotates from 0 to 90 degrees over 240 ms and resets, using the SVG origin. '
       'Give the correct rotation center, the duration and angle for one continuous full turn, '
       'and the right pedal position at 240 ms. SVG y increases downward. Reply only with a '
       'JSON array [centerX,centerY,durationMs,angleDegrees,pedalX,pedalY] of integers.',
       [385, 380, 960, 360, 385, 402])


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def measure(url, log, arm, task, seed, share):
    prompt, expected = SVG if task == 'svg' else TASKS[task]
    body = dict(model=MODEL, messages=[dict(role='user', content=prompt)], seed=seed,
                max_completion_tokens=65536, reasoning_effort='high', temperature=1.0,
                stream=True, stream_options={'include_usage': True}, strata_checkpoint=False)
    if task == 'tool':
        body['tools'] = [TOOL]
    if share is not None:
        body['strata_tune'] = {'pcie_frac': share}
    request = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
    start = log.stat().st_size
    t = time.perf_counter()
    content, calls, reasoning = '', {}, ''
    first = finish = usage = None
    with urllib.request.urlopen(request, timeout=2700) as response:
        for line in response:
            if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]':
                continue
            obj = json.loads(line[6:])
            if 'error' in obj:
                raise RuntimeError(str(obj['error'])[:160])
            usage = obj.get('usage') or usage
            for c in obj.get('choices', []):
                d = c.get('delta', {})
                finish = c.get('finish_reason') or finish
                if first is None and any(d.get(k) for k in ('reasoning_content', 'content', 'tool_calls')):
                    first = round(time.perf_counter() - t, 3)
                content += d.get('content') or ''
                reasoning += d.get('reasoning_content') or ''
                for call in d.get('tool_calls') or []:
                    f = call.get('function') or {}
                    parts = calls.setdefault(call['index'], ['', ''])
                    parts[0] += f.get('name') or ''
                    parts[1] += f.get('arguments') or ''
    elapsed = round(time.perf_counter() - t, 3)
    for _ in range(20):
        with log.open('rb') as fp:
            fp.seek(start)
            delta = fp.read().decode('utf-8', 'replace')
        times = re.findall(r'prompt (\d+) tokens = (\d+) reused .*? (\d+) generated in (\d+) ms', delta)
        if times:
            break
        time.sleep(.1)
    if len(times) != 1 or int(times[0][2]) != usage['completion_tokens']:
        raise RuntimeError('Check engine log for a concurrent request or incomplete timing')
    n, reuse, tokens, ms = map(int, times[0])
    answer = content.strip()
    passed = False
    try:
        if task == 'tool':
            if len(calls) == 1 and calls[0][0] == 'lookup':
                answer = json.loads(calls[0][1])
                passed = finish == 'tool_calls' and answer == expected and not content.strip()
        else:
            if task in ('report', 'svg'):
                answer = json.loads(answer)
            passed = finish == 'stop' and not calls and answer == expected
    except (ValueError, KeyError):
        pass
    return dict(arm=arm, task=task, seed=seed, request=digest(body), share=share, prompt=n, reuse=reuse, tokens=tokens,
                thought=usage.get('completion_tokens_details', {}).get('reasoning_tokens'), ms=ms,
                tps=round(1000*tokens/ms, 2), first=first, elapsed=elapsed, finish=finish, passed=passed,
                answer=digest(answer), full=digest([reasoning, content, calls, finish]))


def run(port, log, arm, seeds, output, share=None, svg=False):
    url = f'http://127.0.0.1:{port}'
    with urllib.request.urlopen(url + '/health', timeout=10) as r:
        state = json.load(r)
        assert state['model'] == MODEL and state['max_context'] == 262144
    with urllib.request.urlopen(url + '/settings', timeout=10) as r:
        assert json.load(r)['defaults'] == {'reasoning_budget_tokens': 32768}
    for seed in seeds:
        for task in [*TASKS, *(['svg'] if svg else [])]:
            row = measure(url, log, arm, task, seed, share)
            with output.open('a', encoding='utf8') as fp:
                fp.write(json.dumps(row) + '\n')
            print(time.strftime('%H:%M:%S'), arm, seed, task, row['passed'], row['tokens'],
                  row['tps'], row['elapsed'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('port', type=int)
    p.add_argument('log', type=Path)
    p.add_argument('arm')
    p.add_argument('output', type=Path)
    p.add_argument('seeds', nargs='+', type=int)
    p.add_argument('--share', type=float, choices=[.4])
    p.add_argument('--svg', action='store_true')
    args = p.parse_args()
    run(args.port, args.log, args.arm, args.seeds, args.output, args.share, args.svg)
