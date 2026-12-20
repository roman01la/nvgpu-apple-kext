"""Summarize nvgpu-brokerd PTIMER capture or stream a joined queue timeline."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import json
import math
import statistics
import sys

METRICS = ("graphics_khz", "sm_khz", "memory_khz", "gpu_pct", "fb_pct")
MAX_SKEW_NS = 150_000_000


def summary(values):
    if not values:
        return "unavailable"
    values = sorted(values)
    return dict(n=len(values), median=statistics.median(values),
                p95=values[math.ceil(.95 * len(values)) - 1], max=values[-1])


def report(stream, timeline=None):
    stamps, anchors = [], []
    metrics = defaultdict(list)
    previous = {}
    counters = Counter(samples=0, submits=0, incomplete=0, invalid=0, failed=0)
    timings = defaultdict(list)
    trailer = None
    if timeline:
        writer = csv.writer(timeline)
        writer.writerow(["id", "client", "channel", "engines", "host_ns", "start_ns",
                         "end_ns", "elapsed_ns", "sample_delta_ns", "read_ns", *METRICS])
    for line in stream:
        row = json.loads(line)
        kind = row["type"]
        if trailer is not None:
            raise ValueError("extra data after capture footer")
        if kind == "end":
            trailer = row
        elif kind == "sample":
            counters["samples"] += 1
            if counters["submits"]:
                raise ValueError("out of order telemetry")
            if row["gpu_ns"] in (0, 2**64 - 1) or (stamps and row["gpu_ns"] <= stamps[-1]):
                counters["bad_anchors"] += 1
                continue
            stamps.append(row["gpu_ns"])
            anchors.append(row)
            for stamp, fields in (("clock_stamp", METRICS[:3]), ("util_stamp", METRICS[3:])):
                # An unchanged firmware token does not establish a fresh sample.
                token = row[stamp]
                if not token or token == previous.get(stamp):
                    counters[stamp + "_missing_or_repeated"] += 1
                    for key in fields:
                        row[key] = -1
                    continue
                previous[stamp] = token
                for key in fields:
                    if row[key] >= 0:
                        metrics[key].append(row[key])
        elif kind == "queue":
            counters["submits"] += 1
            a, b = row["start_ns"], row["end_ns"]
            if row["failed"]:
                counters["failed"] += 1
                continue
            if not a or not b:
                counters["incomplete"] += 1
                continue
            if not 0 < a < b < 2**64 - 1:
                counters["invalid"] += 1
                continue
            group = f'{row["client"]}/{row["channel"]}/{row["engines"]}'
            timings[group].append(b - a)
            midpoint = (a + b) // 2
            i = bisect_left(stamps, midpoint)
            near = min(anchors[max(0, i-1):i+1], default=None,
                       key=lambda s: abs(s["gpu_ns"] - midpoint))
            if near is None or abs(near["gpu_ns"] - midpoint) > MAX_SKEW_NS:
                counters["unaligned"] += 1
                near = None
            if timeline:
                writer.writerow([row["id"], row["client"], row["channel"], row["engines"],
                                 row["host_ns"], a, b, b-a,
                                 near["gpu_ns"] - midpoint if near else "",
                                 near["read_ns"] if near else "",
                                 *(near[k] if near and near[k] >= 0 else "" for k in METRICS)])
        else:
            raise ValueError("unknown capture record")
    if not trailer or trailer["version"] != 1 or any(
            trailer[k] != counters[k] for k in ("samples", "submits")):
        raise ValueError("missing or inconsistent v1 capture footer")
    return {"footer": trailer, "counts": dict(counters),
            "telemetry": {k: summary(metrics[k]) for k in METRICS},
            "queue_elapsed_ns_by_client_channel_mask": {
                k: summary(v) for k, v in sorted(timings.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture")
    parser.add_argument("--timeline", action="store_true",
                        help="CSV on stdout, summary on stderr")
    args = parser.parse_args()
    try:
        with open(args.capture, encoding="utf-8") as src:
            result = report(src, sys.stdout if args.timeline else None)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2), file=sys.stderr if args.timeline else sys.stdout)
    return 0 if result["footer"]["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
