"""Validate a 64-token warmup and a 512-token singleton gap profile."""
import argparse
from pathlib import Path
from statistics import mean

STAGES = ("combine boundary ple hc0 gdn_in gdn_step gdn_out qsa hc1 "
          "router bell prep poll").split()


def parse(path):
    rows = []
    for line in path.read_text(encoding="utf8", errors="replace").splitlines():
        if not line.startswith("strata gap_us: "):
            continue
        r = {k: float(v) for k, v in (item.split("=") for item in line.split()[2:])}
        if r["windows"] != 64 or r["gaps"] != 47 or r["mode"] not in (1, 2):
            raise ValueError("wrong profile shape")
        if not (0 < r["poll"] <= r["total"] and 0 < r["host_parallel"] < r["total"]):
            raise ValueError("missing fence or host stamps")
        if r["mode"] == 2:
            if abs(sum(r[k] for k in STAGES) - r["total"]) > .01:
                raise ValueError("gap partition does not close")
            hc = r["hc_norm"] + r["hc_down"] + r["hc_up"]
            if abs(hc - r["hc0"] - r["hc1"]) > .01:
                raise ValueError("incomplete HC stamps")
        rows.append(r)
    if len(rows) != 9 or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError("expected 64 + 512 complete singleton windows")
    return {k: round(mean(r[k] for r in rows[1:]), 3) for k in rows[0]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", nargs="+", type=Path)
    for log in cli.parse_args().log:
        print(log.name, parse(log))
