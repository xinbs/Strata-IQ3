"""Summarize complete groups of 48 layers. Times in microseconds."""
import argparse
import csv
from pathlib import Path

FIELDS = ("setup_us", "gate_us", "resident_us", "mapped_us", "overlap_us",
          "join_sync_us", "mapped_tail_us", "mapped_last_percent", "bytes",
          "idle_us", "staged_us", "cpu_wait_us", "next_us", "join_us")


def aggregate(log, skip=0):
    if skip < 0:
        raise ValueError("negative block offset")
    blocks = [[] for _ in range(48)]
    pending = {}
    for line in log.splitlines():
        if not line.startswith(("iq3-split ", "iq3-stage ", "iq3-path ")):
            continue
        tag, key, *data = line.split()
        k = int(key)
        row = pending.setdefault(k, {})
        row[tag] = list(map(float, data))
        if tag != "iq3-path":
            continue
        del pending[k]
        if "iq3-split" not in row or "iq3-stage" not in row:
            raise ValueError(f"missing split or join at layer {k}")
        n, setup, gate, res, copy, overlap, sync, tail, last, size = row["iq3-split"]
        join, staged, joins = row["iq3-stage"]
        _, jobs, _, gpu, wait, gap, gaps = row[tag]
        if n != 256 or joins != n or gaps != (0 if k == 47 else n):
            raise ValueError(f"incomplete timing at layer {k}")
        idle = join - setup - res - copy + overlap - sync
        if not (0 <= overlap <= min(res, copy) and 0 <= tail <= copy and
                abs(join + staged - gpu) < .025 and idle >= -.02 and 0 <= last <= n):
            raise ValueError(f"inconsistent timing at layer {k}")
        blocks[k].append((setup, gate, res, copy, overlap, sync, tail, 100*last/n,
                          None if jobs and not size else size, max(idle, 0), staged, wait, gap, join))
    count = min(map(len, blocks)) - skip
    if count <= 0:
        raise ValueError("need one complete timing group")
    # The first diagnostic build counted bytes using the optional reuse
    # slots' stride. No slots were allocated on that run.
    def average(column):
        return None if None in column else round(sum(column)/count, 4)

    return [[layer, 256*count, *map(average, zip(*samples[skip:skip+count]))]
            for layer, samples in enumerate(blocks)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--skip-blocks", type=int, default=0,
                        help="discard initial 256-window blocks, including any mixed block")
    args = parser.parse_args()
    rows = aggregate(args.log.read_text(encoding="utf8", errors="replace"), args.skip_blocks)
    with args.csv.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["layer", "samples", *FIELDS])
        writer.writerows(rows)
    print(rows[0][1], "samples per layer")
    for name, column in zip(FIELDS, list(zip(*rows))[2:]):
        print(name, "unavailable" if None in column else
              round(sum(column)/(48 if name.endswith("percent") else 1), 3))


if __name__ == "__main__":
    main()
