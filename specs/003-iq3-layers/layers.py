"""Aggregate 128-step single-token diagnostic blocks into a per-layer CSV."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import re
import struct
import sys


def read(log, layout, profile, slots):
    raw = Path(profile).read_bytes()
    assert struct.unpack_from('<4s3I', raw) == (b'STRP', 1, 48, 512)
    counts = Counter(l for l, _ in struct.iter_unpack('<HH', raw[24:24+4*slots]))
    types = {l: (gu, down) for l, gu, down, *_ in
             (map(int, line.split()[:3]) for line in Path(layout).read_text().splitlines() if line and line[0].isdigit())}
    data = defaultdict(list)
    for line in Path(log).read_text(errors='replace').splitlines():
        m = re.search(r'iq3-(cpu|gpu) (\d+) (.*)', line)
        if m:
            values = list(map(float, m[3].split()))
            if m[1] == 'cpu':
                assert sum(values[:3]) == 1280
            data[m[1], int(m[2])].append(values)
    for l in range(48):
        def mean(key, size):
            samples = data[key, l]
            if not samples or any(len(x) != size for x in samples):
                raise ValueError(f'incomplete {key} layer {l}')
            return [sum(v) / (128 * len(samples)) for v in zip(*samples)]
        h, p, c, plan, pool = mean('cpu', 5)
        times = [h, p, c, plan*1000, pool*1000] + [t/1000 for t in mean('gpu', 7)]
        yield [l, *types[l], counts[l], len(data['cpu', l])*128, len(data['gpu', l])*128,
               *[round(t, 3) for t in times]]


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('layer gu down slots host_n gpu_n hits pcie cpu plan_us pool_us trunk_us shared_us publish_us hit_us fetch_us staged_us wait_us'.split())
    out.writerows(read(*sys.argv[1:4], int(sys.argv[4])))
