"""Offline IQ3 STRP v1 experiment. Never modify the source profile."""
import argparse
from collections import Counter
from pathlib import Path
import struct


def rebalance(raw, layout, slots, floor):
    n = 48 * 512
    if len(raw) != 24 + 8*n or struct.unpack_from('<4s5I', raw) != (b'STRP', 1, 48, 512, n, n):
        raise ValueError('Full ranked 48 x 512 STRP v1 required')
    if not 0 < slots <= n or not 0 <= floor <= 512:
        raise ValueError('Invalid capacity')
    fmt = {}
    for line in layout.splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            l, gu, down, _, size = map(int, line.split()[:5])
            if l in fmt or size <= 0:
                raise ValueError('Invalid layer')
            fmt[l] = gu, down, size
    if set(fmt) != set(range(48)):
        raise ValueError('Incomplete layout')
    pairs = list(struct.iter_unpack('<HH', raw[24:24+4*n]))
    if len(set(pairs)) != n or any(l >= 48 or e >= 512 for l, e in pairs):
        raise ValueError('Expected a permutation')
    layers = [l for l, _ in pairs]
    count = Counter(layers[:slots])
    # Trade the last resident of the largest compatible layer for the next
    # expert of a deficient layer. Never change the format of any slot.
    for target in range(1, floor + 1):
        for l in range(48):
            if count[l] >= target:
                continue
            donors = [d for d in range(48) if fmt[d] == fmt[l] and count[d] > floor]
            if not donors:
                continue
            donor = max(donors, key=count.get)
            i = next(i for i in reversed(range(slots)) if layers[i] == donor)
            j = layers.index(l, slots)
            layers[i], layers[j] = l, donor
            count[l] += 1
            count[donor] -= 1
    # Preserve rank order within every layer, including the nonresident tail.
    order = [[] for _ in range(48)]
    for l, e in reversed(pairs):
        order[l].append(e)
    out = bytearray(raw)
    for rank, l in enumerate(layers):
        e = order[l].pop()
        struct.pack_into('<HH', out, 24 + 4*rank, l, e)
        struct.pack_into('<i', out, 24 + 4*(n + l*512 + e), rank)
    return bytes(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'layout', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--slots', type=int, default=1481)
    parser.add_argument('--floor', type=int, default=16)
    a = parser.parse_args()
    result = rebalance(a.source.read_bytes(), a.layout.read_text(), a.slots, a.floor)
    with a.output.open('xb') as fp:
        fp.write(result)
