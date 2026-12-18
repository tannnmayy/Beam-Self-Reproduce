"""Print the numbers behind the Step 1 questions, from two explore.py recordings.

    python analyze.py --scores data/raw/scores.jsonl --tags data/raw/tags.jsonl
"""

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime

REVERTED = "mw-reverted"


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a blank line, or the last line while explore.py is still writing it
    return rows


def when(text):
    """Parse an ISO-8601 time such as 2026-12-16T10:00:00Z."""
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def summary(values, unit):
    values = sorted(values)
    if not values:
        return "no values"
    p90 = values[int(0.9 * (len(values) - 1))]
    return (f"n={len(values)}  min={values[0]:.1f}  median={statistics.median(values):.1f}"
            f"  p90={p90:.1f}  max={values[-1]:.1f} {unit}")


def overview_and_resume(name, rows):
    times = [when(r["event"]["meta"]["dt"]) for r in rows]
    print(f"\n== {name}: {len(rows)} events, event time {min(times):%H:%M:%S} "
          f"to {max(times):%H:%M:%S} UTC")
    print("   example id:", rows[0]["id"])

    # Q3: duplicates (the same event saved twice) and holes in time.
    counts = Counter(r["event"]["meta"]["id"] for r in rows)
    print("   Q3 duplicate events:", sum(c - 1 for c in counts.values() if c > 1))
    gaps = sorted(((b - a).total_seconds(), a) for a, b in zip(times, times[1:]))
    for seconds, start in gaps[-3:][::-1]:
        print(f"   Q3 big gap: {seconds:.0f} s after {start:%H:%M:%S}")

    # Q4: how far behind our clock the event time was when it arrived.
    lags = [(when(r["received"]) - t).total_seconds() for r, t in zip(rows, times)]
    print("   Q4 arrival lag:", summary(lags, "s"))
    late, newest = 0, times[0]
    for t in times[1:]:
        if t < newest:
            late += 1
        newest = max(newest, t)
    print(f"   Q4 arrived out of order: {late} of {len(times)}")


def main():
    parser = argparse.ArgumentParser(description="Numbers for the Step 1 questions.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--tags", required=True)
    args = parser.parse_args()

    scores, tags = load(args.scores), load(args.tags)
    overview_and_resume("scores", scores)
    overview_and_resume("tags", tags)

    # Q1: the same edit seen from both streams.
    scored = {(r["event"]["wiki_id"], r["event"]["revision"]["rev_id"]): r
              for r in scores}
    tagged = {(r["event"]["database"], r["event"]["rev_id"]) for r in tags}
    print(f"\nQ1 edits in both recordings (wiki + revision id): "
          f"{len(tagged & set(scored))} of {len(tagged)} tagged edits")

    # Q2: tag changes that *add* mw-reverted.
    newly = [r for r in tags
             if REVERTED in r["event"]["tags"]
             and REVERTED not in r["event"].get("prior_state", {}).get("tags", [])]
    print(f"Q2 tag changes that newly add {REVERTED}: {len(newly)} of {len(tags)}")

    # Q5: how long after the edit its revert tag arrived.
    delays = [(when(r["event"]["meta"]["dt"]) - when(r["event"]["rev_timestamp"]))
              .total_seconds() / 60 for r in newly]
    print("Q5 edit -> revert tag:", summary(delays, "min"))
    caught = [r for r in newly
              if (r["event"]["database"], r["event"]["rev_id"]) in scored]
    print(f"Q5 reverted edits whose score is also in the scores recording: {len(caught)}")

    # Q6: Wikimedia's revert risk.
    risks = [r["event"]["predicted_classification"]["probabilities"]["true"]
             for r in scores]
    above = sum(p > 0.5 for p in risks)
    print(f"Q6 risk above 0.5: {above} of {len(risks)} ({100 * above / len(risks):.1f}%)")
    buckets = Counter(min(int(p * 10), 9) for p in risks)
    for b in range(10):
        print(f"   {b / 10:.1f}-{(b + 1) / 10:.1f}: {'#' * (40 * buckets[b] // len(risks))} "
              f"{buckets[b]}")


if __name__ == "__main__":
    main()
    