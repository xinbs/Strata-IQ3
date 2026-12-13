"""Summarize the opt-in singleton timeline. Input is an isolated engine log."""
import argparse
import csv
from pathlib import Path
from statistics import mean


def parse(log):
    rows = [[] for _ in range(48)]
    stages = [[] for _ in range(48)]
    for line in log.splitlines():
        if line.startswith("iq3-path "):
            _, k, *values = line.split()
            assert len(values) == 7
            rows[int(k)].append(tuple(map(float, values)))
        elif line.startswith("iq3-stage "):
            _, k, *values = line.split()
            assert len(values) == 3
            stages[int(k)].append(tuple(map(float, values)))
    count = min(map(len, rows))
    if not count:
        raise ValueError("No complete block for all 48 layers")
    result = []
    for k, layer in enumerate(rows):
        cpu, pcie, host, gpu, wait, gap, n = zip(*layer[:count])
        # The last layer has no in-window successor.
        assert (k == 47 and not any(n)) or (k < 47 and all(x == 256 for x in n))
        data = [mean(v) for v in (cpu, pcie, host, gpu, wait, gap)]
        if any(stages):
            assert len(stages[k]) >= count
            join, staged, n = zip(*stages[k][:count])
            assert all(x == 256 for x in n)
            assert abs(mean(join) + mean(staged) - mean(gpu)) < .025
            data.extend([mean(join), mean(staged)])
        result.append([k, count * 256, *[round(x, 3) for x in data]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = parse(args.log.read_text(encoding="utf8", errors="replace"))
    header = ["layer", "samples", "cpu_jobs", "pcie_jobs", "host_us", "gpu_us", "wait_us", "gap_us"]
    if len(rows[0]) == 10:
        header.extend(["join_us", "staged_us"])
    with args.output.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(rows[0][1], "samples per layer")
    for name, values in zip(header[2:], list(zip(*rows))[2:]):
        print(name, round(sum(values), 3))


if __name__ == "__main__":
    main()
