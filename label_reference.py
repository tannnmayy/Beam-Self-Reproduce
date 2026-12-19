"""Phase 3, step 1: label every scored edit with plain Python (the answer key).

    python label_reference.py --scores data/raw/scores_night.jsonl \
        --tags data/raw/tags_night.jsonl --hours 6 --out out/labels_reference.jsonl
"""

import argparse
import json
import os
from collections import Counter

from labels import (coverage_of, label_edit, parse_line, revert_record,
                    score_record, to_iso)


def reference_labels(score_events, tag_events, hours, coverage=(None, None)):
    """Plain loops and dictionaries: one label per scored edit."""
    scores = {}
    for event in score_events:
        record = score_record(event)
        scores.setdefault(record["key"], record)   # keep the first score per edit

    first_revert = {}
    for event in tag_events:
        record = revert_record(event)
        if record is None:
            continue
        key = record["key"]
        if key not in first_revert or record["reverted_at"] < first_revert[key]:
            first_revert[key] = record["reverted_at"]

    return [label_edit(score, first_revert.get(key), hours, coverage)
            for key, score in scores.items()]


def read_events(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            event = parse_line(line)
            if event is not None:
                yield event


def print_summary(labels):
    counts = Counter(row["label"] for row in labels)
    print("labels:", dict(counts))
    known = [row for row in labels if row["label"] != "unknown"]
    positives = sum(row["label"] == "reverted" for row in known)
    print(f"eligible (not unknown): {len(known)}, reverted: {positives} "
          f"({100 * positives / max(1, len(known)):.2f}%)")
    for threshold in (0.5, 0.9):
        alerts = [row for row in known if row["risk"] > threshold]
        hits = sum(row["label"] == "reverted" for row in alerts)
        precision = hits / len(alerts) if alerts else float("nan")
        recall = hits / positives if positives else float("nan")
        print(f"risk > {threshold}: alerts {len(alerts)}, precision {precision:.3f}, recall {recall:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Plain-Python reference labels.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--tags", required=True)
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    coverage = coverage_of(args.scores, args.tags)
    print("coverage:", to_iso(coverage[0]), "to", to_iso(coverage[1]))
    labels = reference_labels(read_events(args.scores), read_events(args.tags),
                              args.hours, coverage)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in labels:
            f.write(json.dumps(row) + "\n")
    print_summary(labels)


if __name__ == "__main__":
    main()
