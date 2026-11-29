"""Verify one completed XDNA command per frame submitted by the benchmark."""
import argparse
import json
import re
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("pid", type=int)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text())
    event = re.compile(
        r"(\d+\.\d+): xdna_job: fence=\(context:(\d+), seqno:(\d+)\), "
        rf"hwctx\.{args.pid}\.\d+ seq#:\d+ (sent to device|signaling fence),"
    )
    sent, completed = {}, {}
    with args.trace.open() as trace:
        for line in trace:
            match = event.search(line)
            if match is None:
                continue
            time, context, sequence, kind = match.groups()
            key = int(context), int(sequence)
            events = sent if kind == "sent to device" else completed
            if key in events:
                raise SystemExit(f"Duplicate {kind} for {key}")
            events[key] = float(time)
    warmup = 5
    warm_start = metrics["frames"] + warmup
    expected = warm_start + metrics["repeats"]
    if len(sent) != expected or sent.keys() != completed.keys():
        raise SystemExit(f"Expected {expected} complete jobs, got {len(sent)} sent and {len(completed)} completions")
    keys = sorted(sent, key=sent.__getitem__)
    if any(completed[key] <= sent[key] for key in keys):
        raise SystemExit("NPU completion preceded its submission")
    measured = keys[warm_start:]
    warm = sorted((completed[key] - sent[key]) * 1000 for key in measured)
    summary = {
        "pid": args.pid,
        "completed_jobs": expected,
        "measured_jobs": len(warm),
        "device_to_fence_p50_ms": statistics.median(warm),
        "device_to_fence_p95_ms": warm[(95 * len(warm) - 1) // 100],
        "device_to_fence_max_ms": warm[-1],
    }
    if metrics.get("period_us") and len(measured) > 1:
        spacing = sorted((sent[second] - sent[first]) * 1000
                         for first, second in zip(measured, measured[1:]))
        summary["submission_spacing_p50_ms"] = statistics.median(spacing)
        summary["submission_spacing_p95_ms"] = spacing[(95 * len(spacing) - 1) // 100]
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
