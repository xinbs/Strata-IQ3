"""Verify local dynamic-router runs, retain only aggregated counters and hashes."""
from pathlib import Path
import hashlib
import json
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / '003-iq3-layers'))
from report import annotate, compare


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def collect(root):
    scored = read(root / 'trials.jsonl')
    preflight = read(root / 'profiles.jsonl')
    assert len(preflight) == 6 and all(r['passed'] for r in preflight)
    assert all(r['share'] is None for r in scored + preflight)
    configs, runs = [], []
    for arm in ('P', 'A', 'B'):
        folder = root / arm
        config = json.loads((folder / 'test.json').read_text())
        assert not config['mtp']
        env = config.pop('env')
        for key in ('STRATA_IQ3_COST', 'STRATA_IQ3_EXCHANGE', 'STRATA_IQ3_INTERLEAVE'):
            assert env.pop(key, None) == (None if arm == 'A' else '1')
        assert env.pop('STRATA_ADAPT_CHECKRES', None) == ('1' if arm == 'P' else None)
        config.pop('log')
        config['exe'] = hashlib.sha256((folder / 'strata.exe').read_bytes()).hexdigest()
        configs.append((config, env))
        log = folder / 'engine.log'
        annotate(preflight if arm == 'P' else [r for r in scored if r['arm'][0] == arm], log)
        blocks = log.read_text(errors='replace').split('engine started:')[1:]
        assert len(blocks) == (1 if arm == 'P' else 2)
        for i, block in enumerate(blocks):
            assert 'expert cache 1481 slots' in block and 'GATE=STRATA_CPU_IQ_ALL_EXACT1 active=1' in block
            assert '--max-context 262144' in block and '--mtp ' not in block
            checks = re.findall(r'res check: (\d+) windows, (\d+) with mismatches .*?, (\d+) layer-windows', block)
            assert bool(checks) == (arm == 'P') and all(b == c == '0' for _, b, c in checks)
            assert 'res check: window ' not in block and 'res check: the read-back failed' not in block
            swaps = re.findall(r'iq3-cache: rounds=(\d+) cross-layer=(\d+)', block)
            costs = re.findall(r'iq3-cost: decisions=(\d+) more=(\d+) fewer=(\d+)', block)
            if arm == 'A':
                assert not swaps and not costs
            else:
                assert swaps and costs and int(swaps[-1][1]) > 0 and sum(map(int, costs[-1][1:])) > 0
            runs.append(dict(arm=arm+str(0 if arm=='P' else i+1),
                             base=re.findall(r'PCIe share: .*? -> pcie_frac ([0-9.]+)', block),
                             cache=list(map(int, swaps[-1])) if swaps else None,
                             work=list(map(int, costs[-1])) if costs else None,
                             checked=int(checks[-1][0]) if checks else None))
    assert configs[0] == configs[1] == configs[2]
    compare(scored)
    return scored, runs


if __name__ == '__main__':
    root = Path(sys.argv[1])
    scored, runs = collect(root)
    (root/'verified.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in scored))
    print(json.dumps(runs))
