"""Check capacity, rank, format and identity against the local pack."""
from collections import Counter
from pathlib import Path
import struct
import sys

from rebalance import rebalance


def check(raw, layout):
    slots, n = 1481, 48*512
    size = {int(a[0]): (a[1], a[2], a[4]) for a in map(str.split, layout.splitlines())
            if a and a[0].isdigit()}
    changed = rebalance(raw, layout, slots, 16)
    assert rebalance(raw, layout, slots, 0) == raw
    assert rebalance(changed, layout, slots, 16) == changed
    before, after = [list(struct.iter_unpack('<HH', x[24:24+4*n])) for x in (raw, changed)]
    assert sorted(before) == sorted(after)
    assert [size[l] for l, _ in after] == [size[l] for l, _ in before]
    for l in range(48):
        assert [e for i, e in before if i == l] == [e for i, e in after if i == l]
    for i, (l, e) in enumerate(after):
        assert struct.unpack_from('<i', changed, 24 + 4*(n + l*512 + e))[0] == i
    a, b = [Counter(l for l, _ in pairs[:slots]) for pairs in (before, after)]
    assert min(b.values()) >= 16 and len(b) == 48
    print('Slot changes', {l: (a[l], b[l]) for l in range(48) if a[l] != b[l]})
    for broken in (raw[:-1], raw[:24]+raw[28:32]+raw[28:]):
        try:
            rebalance(broken, layout, slots, 16)
        except ValueError:
            continue
        raise AssertionError('accepted malformed profile')


if __name__ == '__main__':
    check(Path(sys.argv[1]).read_bytes(), Path(sys.argv[2]).read_text())
