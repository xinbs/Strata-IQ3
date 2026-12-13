"""Compare the checked-out server with the upstream baseline, without loading a model."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'terminal'))
from serve import frontend
from serve.server import _token_csv

old = types.ModuleType('upstream_frontend')
sys.modules[old.__name__] = old
source = subprocess.check_output(['git', 'show', '68d642db5:terminal/serve/frontend.py'], cwd=root)
exec(compile(source, 'upstream_frontend.py', 'exec'), old.__dict__)


def stream(mod, text, step=4):
    p = mod.OutputParser(thinking=False, tools=[{'name': 'Write'}], stream_tools=True, recover=True)
    events = []
    for k in range(0, len(text), step):
        events.extend(p.feed(text[k:k+step]))
    events.extend(p.finish('stop'))
    return [(e.kind, e.text, (e.call.name, e.call.arguments) if e.call else None) for e in events]


def measure(label, before, after, arg, reps=5):
    expected = before(arg)
    assert expected == after(arg)
    samples = [[], []]
    for i in range(reps):
        for k in (i % 2, 1 - i % 2):
            fn = (before, after)[k]
            start = time.perf_counter()
            result = fn(arg)
            samples[k].append(round(1000 * (time.perf_counter() - start), 3))
            assert result == expected
    print(label, 'ms', *map(statistics.median, samples), samples, flush=True)


def original(ids):
    return ','.join(str(int(t)) for t in ids)


if __name__ == '__main__':
    for wrapper in ('', '<arguments>'):
        head = '<tool_call>\n<function=Write>\n' + wrapper
        tail = ('</arguments>' if wrapper else '') + '</function>\n</tool_call>'
        for v in ['a}b"c', '中\\文', {'n': [1, 2]}, [False, 'x'], '']:
            body = json.dumps({'content': v}, ensure_ascii=False)
            for text in [head + body + tail, head + body[:-1], head + body + tail + head + body + tail]:
                for step in [1, 3, 17, len(text)]:
                    assert stream(old, text, step) == stream(frontend, text, step)
        msg = head + json.dumps({'content': 'lead } ' + 'long_text ' * 4100}) + tail
        assert any(e[0] == 'tool_call' for e in stream(old, msg))
        measure(wrapper or 'bare', lambda s: stream(old, s), lambda s: stream(frontend, s), msg)
    for ids in [[], [1, '02', -3, False, 1.5, 2**63]]:
        assert original(iter(ids)) == _token_csv(iter(ids))
    for size in [8192, 221184]:
        measure(size, original, _token_csv, [i % 151000 for i in range(size)], 11)
