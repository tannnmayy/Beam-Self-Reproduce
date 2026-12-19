"""Compare two label outputs edit by edit.

    python compare_labels.py out/labels_reference.jsonl out/labels_bounded.jsonl
    python compare_labels.py out/labels_reference.jsonl "out/labels_stream/*.jsonl"
"""

import argparse
import glob
import json
from collections import Counter


def load(pattern):
    """Read label rows; returns (rows by edit key, number of duplicate rows)."""
    rows, duplicates = {}, 0
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row["key"] in rows:
                        duplicates += 1     # streaming output is "at least once"
                    rows[row["key"]] = row
    return rows, duplicates


def main():
    parser = argparse.ArgumentParser(description="Compare two label outputs.")
    parser.add_argument("expected")
    parser.add_argument("actual")
    args = parser.parse_args()

    (expected, dup_e), (actual, dup_a) = load(args.expected), load(args.actual)
    print(f"expected: {len(expected)} edits {dict(Counter(r['label'] for r in expected.values()))}"
          f", duplicate rows: {dup_e}")
    print(f"actual:   {len(actual)} edits {dict(Counter(r['label'] for r in actual.values()))}"
          f", duplicate rows: {dup_a} (removed before comparing)")
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    different = [k for k in expected.keys() & actual.keys()
                 if expected[k]["label"] != actual[k]["label"]
                 or expected[k]["minutes_to_revert"] != actual[k]["minutes_to_revert"]]
    print(f"missing from actual: {len(missing)}, extra in actual: {len(extra)}, "
          f"different label or delay: {len(different)}")
    for k in different[:5]:
        print("  e.g.", k, expected[k]["label"], "vs", actual[k]["label"])
    print("MATCH" if not (missing or extra or different) else "DIFFERENT")


if __name__ == "__main__":
    main()
