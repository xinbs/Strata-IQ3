"""Check matching request bodies and summarize throughput, latency and correctness."""
import collections
import json
from pathlib import Path
import statistics as st
import sys


def load(path):
    rows = collections.defaultdict(dict)
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        row = json.loads(line)
        arm = row['arm'].rstrip('12')
        key = row['seed'], row['task']
        if key in rows[arm]:
            raise ValueError(f'duplicate {key} in {arm}')
        rows[arm][key] = row
    return rows


def metrics(label, rows):
    n = len(rows)
    if not n:
        return
    tokens = sum(r['tokens'] for r in rows)
    ms = sum(r['ms'] for r in rows)
    total = sum(r['elapsed'] for r in rows)
    first = st.median(r['first'] for r in rows)
    ok = sum(r['passed'] for r in rows)
    print(f'{label:16s} {ok}/{n}  tokens={tokens}  decode={1000*tokens/ms:.3f}  '
          f'first={first:.3f}  seconds={total:.3f}  mean={total/n:.3f}')


def compare(path, candidate):
    rows = load(path)
    a, b = rows['A'], rows[candidate]
    tasks = {'arithmetic', 'python', 'tool', 'report', 'retrieval'}
    if candidate == 'C':
        tasks.add('svg')
    expected = {(seed, task) for seed in (101, 202, 303) for task in tasks}
    if set(a) != expected or set(b) != expected:
        raise ValueError('Missing trials or unexpected cases')
    for key in expected:
        for field in ('request', 'prompt', 'reuse', 'seed', 'task'):
            if a[key][field] != b[key][field]:
                raise ValueError(f'Unmatched {key} {field}')
        for r in (a[key], b[key]):
            if r['finish'] == 'length' or not r['passed']:
                print('FAILED', r['arm'], key, r['finish'])
    same = [k for k in expected if a[k]['full'] == b[k]['full']]
    print('Same normalized answer', sum(a[k]['answer'] == b[k]['answer'] for k in expected),
          'same full response', len(same), 'of', len(expected))
    for label, data in rows.items():
        metrics(label, list(data.values()))
        if label == 'daily':
            continue
        metrics(label + ' full match', [data[k] for k in same])
        for task in sorted(tasks):
            metrics(label + ' ' + task, [r for r in data.values() if r['task'] == task])
    print('Candidate faster in', sum(b[k]['elapsed'] < a[k]['elapsed'] for k in expected), 'pairs')


if __name__ == '__main__':
    compare(sys.argv[1], sys.argv[2])
