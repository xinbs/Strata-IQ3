"""Extract one line of verified decode counters per isolated High request."""
import argparse
import json
import re
from pathlib import Path


def metrics(part):
    def ints(pattern):
        hit = re.search(pattern, part)
        if not hit:
            raise ValueError(f"missing counter for {pattern}")
        return tuple(map(int, hit.groups()))

    prompt, tokens, ms, accepted, drafts = ints(
        r"prompt (\d+) tokens = .*? (\d+) generated in (\d+) ms .*?drafts accepted (\d+) of (\d+)")
    mode, admitted, mtp, coupled, windows, rows, cpu, pcie = ints(
        r"decode work: fetch=(\d+) admitted=(\d+) mtp=(\d+) coupled=(\d+) "
        r"windows=(\d+) rows=(\d+) cpu=(\d+) pcie=(\d+)")
    hits, lookups, offload, routed = ints(
        r"\((\d+) hits / (\d+) lookups\); (\d+) more read .*? of all (\d+) routed")
    suffix = re.search(r"suffix drafts: \d+ windows, (\d+) of (\d+)", part)
    kept, offered = map(int, suffix.groups()) if suffix else (0, 0)
    if not (mode == 2 and mtp == coupled and windows > 0 and rows >= windows and
            hits <= lookups and lookups + offload == routed and
            0 <= kept <= offered and 0 <= accepted-kept <= drafts-offered and
            0 <= admitted <= pcie and rows == windows + drafts and routed == rows*480):
        raise ValueError("inconsistent decode counters")
    return dict(prompt=prompt, tokens=tokens, ms=ms, mtp=mtp, coupled=coupled,
                admissions=admitted, windows=windows, rows=rows,
                cpu_jobs=cpu, pcie_jobs=pcie, hits=hits, offload=offload, routes=routed,
                mtp_accepted=accepted-kept, mtp_offered=drafts-offered,
                suffix_accepted=kept, suffix_offered=offered)


def pooled(rows):
    values = {k: sum(r[k] for r in rows) for k in rows[0] if k not in
              ("task", "seed", "prompt", "mtp", "coupled")}
    tokens, drafts = values["tokens"], values["mtp_offered"]
    return dict(values,
                tok_s=round(tokens*1000/values["ms"], 3),
                ms_token=round(values["ms"]/tokens, 3),
                tokens_window=round(tokens/values["windows"], 3),
                rows_window=round(values["rows"]/values["windows"], 3),
                jobs_token=round((values["cpu_jobs"]+values["pcie_jobs"])/tokens, 3),
                hit_percent=round(100*values["hits"]/values["routes"], 3),
                mtp_percent=round(100*values["mtp_accepted"]/drafts, 3) if drafts else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("arm", choices=["native", "coupled", "selective"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.requests.read_text().splitlines()]
    requests = [r for r in records if r["arm"] == args.arm]
    raw = args.log.read_text(encoding="utf8", errors="replace")
    parts = re.split(r"(?=^strata serve: prompt \d+ tokens = )", raw, flags=re.M)
    if not requests or len(parts) != len(requests)+2:
        raise ValueError("expected one warmup followed by isolated requests")
    rows = []
    for request, part in zip(requests, parts[2:]):
        counters = metrics(part)
        if counters["mtp"] != int(args.arm != "native"):
            raise ValueError("unexpected draft mode")
        if not request["passed"] or any(request[k] != counters[k] for k in ("prompt", "tokens", "ms")):
            raise ValueError("request or timing mismatch")
        rows.append(dict(task=request["task"], seed=request["seed"], **counters))
    long_rows = [r for r in rows if r["task"] == "svg"]
    report = dict(requests=rows, all_requests=pooled(rows),
                  long_requests=pooled(long_rows) if long_rows else None)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(report["all_requests"])
    print(report["long_requests"])


if __name__ == "__main__":
    main()
