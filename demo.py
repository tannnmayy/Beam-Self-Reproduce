"""One command to reproduce the results on the public synthetic recording.

    python demo.py

Runs ONE Beam pipeline: read examples/ -> label every edit (Phase 3, bounded)
-> evaluate (Phase 4) -> writes out/demo_results.md and checks the numbers
against examples/expected_results.jsonl. No network, no private data.
The examples use a 1-hour revert window (N = 1) so a 4-hour file is enough.
"""

import argparse
import json
import logging
import os

import apache_beam as beam

from evaluate import build_evaluation, write_results
from label_pipelines import build_bounded
from labels import coverage_of

SCORES = "examples/scores_sample.jsonl"
TAGS = "examples/tags_sample.jsonl"
EXPECTED = "examples/expected_results.jsonl"


def run(out_prefix="out/demo_results", hours=1):
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    coverage = coverage_of(SCORES, TAGS)
    raw = out_prefix + ".raw.jsonl"
    with beam.Pipeline() as p:
        labels = build_bounded(p, SCORES, TAGS, hours, coverage)
        (build_evaluation(labels)
         | "To JSON" >> beam.Map(json.dumps)
         | "Write" >> beam.io.WriteToText(raw, shard_name_template=""))
    return write_results(raw, out_prefix)


def main():
    parser = argparse.ArgumentParser(description="Reproduce the demo results.")
    parser.add_argument("--update-expected", action="store_true",
                        help="save these results as the new expected answer")
    args = parser.parse_args()

    results, report = run()
    print(report)
    if args.update_expected:
        with open(EXPECTED, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        print("saved as", EXPECTED)
        return
    with open(EXPECTED, encoding="utf-8") as f:
        expected = [json.loads(line) for line in f if line.strip()]
    print("matches the expected results" if results == expected
          else "DIFFERENT from the expected results")


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    main()
