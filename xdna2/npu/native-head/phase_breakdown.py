"""Split driver timing by stage for a serial two-command trace."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

from run import stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", type=Path)
    path = parser.parse_args().profile
    pid = int((path / "pid").read_text())
    event = re.compile(r"(\d+\.\d+): xdna_job: fence=\(context:(\d+), seqno:(\d+)\), "
                       rf"hwctx\.{pid}\.\d+ seq#:\d+ (sent to device|signaling fence),")
    jobs = defaultdict(dict)
    for line in (path / "ftrace.txt").read_text().splitlines():
        if (match := event.search(line)) is not None:
            timestamp, context, sequence, name = match.groups()
            jobs[context, sequence][name] = float(timestamp)
    completed = [(job["sent to device"], job["signaling fence"]) for job in jobs.values()
                 if "sent to device" in job and "signaling fence" in job]
    phases = defaultdict(lambda: defaultdict(list))
    with (path / "timeline.csv").open() as data:
        for row in csv.DictReader(data):
            boundaries = [("start_mono_raw_ns", "end_mono_raw_ns", "command")]
            if int(row.get("coarse_end_mono_raw_ns", 0)) > int(row["start_mono_raw_ns"]):
                boundaries = [("start_mono_raw_ns", "coarse_end_mono_raw_ns", "projection"),
                              ("coarse_end_mono_raw_ns", "end_mono_raw_ns", "tail")]
            for a, b, stage in boundaries:
                start, end = int(row[a]) / 1e9, int(row[b]) / 1e9
                matching = [(sent, fence) for sent, fence in completed
                            if start - 1e-6 <= sent <= fence <= end + 1e-6]
                if len(matching) != 1:
                    raise ValueError(f"Expected exactly one traced NPU job in {stage} of frame {row['frame']}")
                sent, fence = matching[0]
                for key, duration in (("until_sent", sent-start), ("sent_to_fence", fence-sent),
                                      ("after_fence", end-fence)):
                    phases[stage][key].append(max(0, duration * 1000))
    print(json.dumps({stage: {key: stats(samples) for key, samples in intervals.items()}
                      for stage, intervals in phases.items()}, indent=2))


if __name__ == "__main__":
    main()
