"""Read the last complete pipeline counter record from an isolated engine log."""
import argparse
import json
from pathlib import Path


def summarize(line):
    layers, misses, hits, requested, saved, hints, matched, hint_bytes = map(int, line.split()[1:])
    if not (layers > 0 and 0 <= hits <= misses <= 10 * layers and 0 <= saved <= requested
            and 0 <= matched <= hints <= layers and hint_bytes >= 0):
        raise ValueError("inconsistent pipeline counters")
    scale = 48 / (layers * 1e6)
    return dict(
        layer_visits=layers, window_equivalents=layers / 48,
        regular_cache_misses=misses, secondary_hits=hits,
        requested_bytes=requested, secondary_hit_bytes=saved,
        hints=hints, cpu_matches=matched, hint_byte_limit=hint_bytes,
        match_percent=round(100 * matched / hints, 3) if hints else None,
        secondary_hit_percent=round(100 * hits / misses, 3) if misses else None,
        requested_MB=round(requested * scale, 3),
        avoided_MB=round(saved * scale, 3),
        demand_MB=round((requested - saved) * scale, 3),
        max_hint_MB=round(hint_bytes * scale, 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    last = None
    with args.log.open(encoding="utf8", errors="replace") as stream:
        for line in stream:
            if line.startswith("iq3-pipe "):
                last = line
    if not last:
        raise SystemExit("No pipeline counters recorded")
    print(json.dumps(summarize(last), indent=2))


if __name__ == "__main__":
    main()
