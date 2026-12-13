"""Summarize scored trials. Optional second argument joins raw engine logs."""
import json
from pathlib import Path
import re
from statistics import median
import sys


def annotate(rows, log):
    text = log.read_text(errors='replace')
    timing = re.findall(r'prompt (\d+) tokens = (\d+) reused .*? (\d+) generated in (\d+) ms .*?drafts accepted (\d+) of (\d+)', text)
    cache = re.findall(r'decode expert cache hit rate: .*?\((\d+) hits / (\d+) lookups\); (\d+) more .*?of all (\d+) routed', text)
    assert len(timing) == len(cache)
    trials = iter(rows)
    for t, c in zip(timing, cache):
        prompt, reuse, tokens, ms, accepted, draft = map(int, t)
        if tokens == 1 and prompt == 53:  # service startup probe
            continue
        r = next(trials)
        assert (prompt, reuse, tokens, ms) == tuple(r[k] for k in ('prompt', 'reuse', 'tokens', 'ms'))
        hits, lookups, pcie, routes = map(int, c)
        assert routes == lookups + pcie and 0 <= hits <= lookups
        r.update(hits=hits, cpu=lookups-hits, pcie=pcie, routes=routes, accepted=accepted, draft=draft)
    assert next(trials, None) is None


def summarize(name, rows):
    def total(k):
        return sum(r[k] for r in rows)
    if not rows:
        return
    print(name, f"{total('passed')}/{len(rows)}", total('tokens'),
          f"{1000*total('tokens')/total('ms'):.3f} t/s",
          f"median {median(r['tps'] for r in rows):.2f}",
          f"{total('elapsed'):.2f} s",
          "hit/pcie/cpu", *[round(100*total(k)/total('routes'), 3) for k in ('hits', 'pcie', 'cpu')],
          "drafts", total("accepted"), total("draft"))


def compare(rows):
    a, b = [{(r['seed'], r['task']): r for r in rows if r['arm'].startswith(arm)} for arm in 'AB']
    expected = {(seed, task) for seed in (101, 202, 303)
                for task in ('arithmetic', 'python', 'tool', 'retrieval', 'report', 'svg')}
    assert len(rows) == 36 and set(a) == set(b) == expected
    for k in a:
        assert all(a[k][f] == b[k][f] for f in ('request', 'prompt', 'reuse', 'share'))
    same = [k for k in a if a[k]['full'] == b[k]['full']]
    print('Answers equal', sum(a[k]['answer'] == b[k]['answer'] for k in a), 'full equal', len(same),
          'B faster decode', sum(b[k]['tps'] > a[k]['tps'] for k in a),
          'B faster elapsed', sum(b[k]['elapsed'] < a[k]['elapsed'] for k in a))
    for name, data in zip('AB', (a, b)):
        summarize(name, list(data.values()))
        summarize(name+' matched', [data[k] for k in same])
        summarize(name+' short', [r for r in data.values() if r['task'] != 'svg'])
        summarize(name+' svg', [r for r in data.values() if r['task'] == 'svg'])
        for seed in (101, 202, 303):
            summarize(name+str(seed), [r for r in data.values() if r['seed'] == seed])
            summarize(name+' svg '+str(seed), [data[seed,'svg']])
    assert all(r['passed'] and r['finish'] in ('tool_calls', 'stop') for r in rows)


if __name__ == '__main__':
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    if len(sys.argv) > 2:
        for arm in 'AB':
            annotate([r for r in rows if r['arm'].startswith(arm)], Path(sys.argv[2])/arm/'engine.log')
        if len(sys.argv) > 4:
            # Repeat the whole three-seed batch in order after the background build.
            replay = [json.loads(line) for line in Path(sys.argv[4]).read_text().splitlines()]
            annotate(replay, Path(sys.argv[2])/'R'/'engine.log')
            assert len(replay) == 18 and all(r['arm'] in ('R1', 'R2') for r in replay)
            for r in replay:
                r['arm'] = 'B' + r['arm'][-1]
            original = [r for r in rows if r['arm'].startswith('B')]
            assert [r['request'] for r in original] == [r['request'] for r in replay]
            summarize('Excluded concurrent run', original)
            summarize('Clean repeat', replay)
            rows = [r for r in rows if r['arm'].startswith('A')] + replay
        Path(sys.argv[3]).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    compare(rows)
