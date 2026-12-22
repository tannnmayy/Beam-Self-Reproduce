"""Compare two label outputs edit by edit.

    python compare_labels.py out/labels_reference.jsonl out/labels_bounded.jsonl
    python compare_labels.py out/labels_reference.jsonl "out/labels_stream/*.jsonl"

Ends with an error if they differ, or if there is nothing to compare.
"""

import argparse
import glob
import json
import sys
from collections import Counter


def answer(row):
    return row["label"], row["minutes_to_revert"]


def load(pattern):
    """Read label rows; returns (rows by edit key, number of duplicate rows, edits whose rows disagree)."""
    rows, duplicates, disagree = {}, 0, set()
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    first = rows.setdefault(row["key"], row)
                    if first is not row:
                        duplicates += 1     # streaming output is "at least once"
                        if answer(first) != answer(row):
                            disagree.add(row["key"])
    if not rows:
        sys.exit(f"nothing to compare: no label rows in {pattern}")
    return rows, duplicates, disagree


def main():
    parser = argparse.ArgumentParser(description="Compare two label outputs.")
    parser.add_argument("expected")
    parser.add_argument("actual")
    args = parser.parse_args()

    (expected, dup_e, _), (actual, dup_a, disagree) = load(args.expected), load(args.actual)
    print(f"expected: {len(expected)} edits {dict(Counter(r['label'] for r in expected.values()))}"
          f", duplicate rows: {dup_e}")
    print(f"actual:   {len(actual)} edits {dict(Counter(r['label'] for r in actual.values()))}"
          f", duplicate rows: {dup_a} (removed before comparing)")
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    different = [k for k in expected.keys() & actual.keys() if answer(expected[k]) != answer(actual[k])]
    print(f"missing from actual: {len(missing)}, extra in actual: {len(extra)}, "
          f"different label or delay: {len(different)}, duplicate rows that disagree: {len(disagree)}")
    for k in different[:5]:
        print("  e.g.", k, expected[k]["label"], "vs", actual[k]["label"])
    same = not (missing or extra or different or disagree)
    print("MATCH" if same else "DIFFERENT")
    if not same:
        sys.exit(1)


if __name__ == "__main__":
    main()
