"""Summarize the frame pipeline during an isolated OBS recording."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median


def stats(values):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("No matching samples")
    return {
        "samples": len(ordered),
        "p50_ms": median(ordered),
        "p95_ms": ordered[(95 * len(ordered) - 1) // 100],
        "max_ms": ordered[-1],
    }


def read_events(path):
    events = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            frame = int(row["frame"])
            if frame:
                events.setdefault(frame, {})[row["event"]] = int(row["monotonic_ns"])
    return events


def read_xdna_jobs(path, pid):
    pattern = re.compile(
        r"(\d+\.\d+): xdna_job: fence=\(context:(\d+), seqno:(\d+)\), "
        rf"hwctx\.{pid}\.\d+ seq#:\d+ (sent to device|signaling fence),"
    )
    by_job = {}
    with path.open() as file:
        for line in file:
            match = pattern.search(line)
            if match:
                stamp, context, sequence, event = match.groups()
                job = by_job.setdefault((context, sequence), {})
                if event in job:
                    raise ValueError(f"Duplicate XDNA event for context {context}, job {sequence}")
                job[event] = round(float(stamp) * 1e9)
    if not by_job or any(len(job) != 2 for job in by_job.values()):
        raise ValueError("Expected complete OBS XDNA submissions")
    return [(job["sent to device"], job["signaling fence"]) for job in by_job.values()]


def mask_latency(all_events, start, end):
    uploads = sorted((frame["upload"], frame["begin"]) for frame in all_events
                     if "upload" in frame and "begin" in frame)
    visible = [uploaded for uploaded, _ in uploads if start <= uploaded < end]
    intervals = [(second - first) / 1e6 for first, second in zip(visible, visible[1:])]
    renders = sorted(frame["end"] for frame in all_events if "scale" in frame
                     and "end" in frame and start <= frame["begin"] < end)
    ages = []
    previous_capture = None
    remaining = iter(uploads)
    next_upload = next(remaining, None)
    for rendered in renders:
        while next_upload is not None and next_upload[0] <= rendered:
            previous_capture = next_upload[1]
            next_upload = next(remaining, None)
        if previous_capture is not None:
            ages.append((rendered - previous_capture) / 1e6)
    return {key: stats(values) for key, values in
            (("mask_update_interval", intervals), ("rendered_mask_age", ages)) if values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--xdna-trace", type=Path)
    args = parser.parse_args()
    window = json.loads((args.directory / "obs-video.json").read_text())
    start, end = (int(window[field]) for field in ("startNs", "endNs"))
    jobs = None
    if args.xdna_trace:
        jobs = read_xdna_jobs(args.xdna_trace, int((args.directory / "obs.pid").read_text()))
    summaries = {}
    for path in sorted((args.directory / "timelines").glob("*.csv")):
        all_events = read_events(path).values()
        events = [
            frame for frame in all_events
            if start <= frame.get("begin", 0) < end - 100_000_000
        ]
        if not events:
            continue
        count = {event: sum(event in frame for frame in events)
                 for event in ("begin", "queue", "dequeue", "publish", "upload", "reuse")}
        times = {}
        for key, a, b in (
            ("render", "begin", "end"), ("scale", "begin", "scale"),
            ("stage", "scale", "stage"), ("stage_to_map", "stage", "map"),
            ("map_wait", "map_begin", "map"),
            ("copy_to_queue", "map", "queue"), ("queue_wait", "queue", "dequeue"),
            ("worker", "dequeue", "computed"), ("worker_reuse", "dequeue", "reuse"),
            ("worker_to_publish", "computed", "publish"),
            ("publish_to_upload", "publish", "upload"),
            ("capture_to_upload", "begin", "upload"),
        ):
            values = [(frame[b] - frame[a]) / 1e6 for frame in events if a in frame and b in frame]
            if values:
                if min(values) < 0:
                    raise ValueError(f"Events out of order in {path.name} for {key}")
                times[key] = stats(values)
        times.update(mask_latency(all_events, start, end))
        if jobs is not None:
            intervals = []
            for frame in events:
                if "computed" not in frame:
                    continue
                matches = [
                    (sent, done) for sent, done in jobs
                    if frame["dequeue"] <= sent <= done <= frame["computed"] + 1000
                ]
                if len(matches) != 1:
                    raise ValueError(f"Expected one XDNA job for one worker interval, found {len(matches)}")
                (sent, done), = matches
                intervals.append((sent - frame["dequeue"], done - sent, max(0, frame["computed"] - done)))
            for label, values in zip(
                ("xdna_dequeue_to_submit", "xdna_submit_to_fence", "xdna_fence_to_computed"),
                zip(*intervals, strict=True), strict=True,
            ):
                times[label] = stats([ns / 1e6 for ns in values])
        summaries[path.name] = {"frames": count, "latency": times}
    if not summaries:
        raise SystemExit("No frame timelines overlap the recording")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
