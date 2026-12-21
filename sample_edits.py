"""Phase 5, step 1: choose which labeled edits a language model will judge.

    python sample_edits.py --labels out/labels_reference.jsonl \
        --scores data/raw/scores_night.jsonl --out out/judge/sample.jsonl

Reverts are rare (about 4%), so a random sample would contain few of them.
Instead we sample each group of edits separately (a stratified sample):
  period (early or late) x risk band (Wikimedia's score) x label.
Each chosen edit carries a weight = edits in its group / edits chosen from it,
so weighted totals still describe ALL edits, not just the sample.

"early" is for choosing settings, "late" is for the final test: choosing and
testing on the same edits would make the results look better than they are.
"""

import argparse
import json
import os
import random

BAND_EDGES = (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)
SPLIT = "2026-12-18T21:00:00Z"          # early before, late from here on


def period_of(edit_time):
    return "early" if edit_time < SPLIT else "late"


def band_of(risk):
    """The risk band as text, e.g. "0.5-0.7"; a band includes its upper edge."""
    for low, high in zip(BAND_EDGES, BAND_EDGES[1:]):
        if risk <= high:
            return f"{low}-{high}"
    return f"{BAND_EDGES[-2]}-{BAND_EDGES[-1]}"


def stratified_sample(rows, sizes, seed):
    """rows: known-outcome label rows. sizes: (label, band) -> how many per period."""
    groups = {}
    for row in rows:
        group = (period_of(row["edit_time"]), band_of(row["risk"]), row["label"])
        groups.setdefault(group, []).append(row)
    rng = random.Random(seed)
    chosen = []
    for (period, band, label), members in sorted(groups.items()):
        size = min(len(members), sizes.get((label, band), 0))
        if not size:
            continue
        members.sort(key=lambda r: r["key"])          # same seed -> same sample
        weight = len(members) / size
        for row in rng.sample(members, size):
            chosen.append({**row, "period": period, "band": band, "weight": weight})
    rng.shuffle(chosen)
    return chosen


def parents_and_titles(score_path, keys):
    """The diff needs the edit's parent revision; labels don't carry it."""
    found = {}
    with open(score_path, encoding="utf-8") as f:
        for line in f:
            try:
                event = json.loads(line)["event"]
            except (ValueError, KeyError):
                continue
            key = f"{event['wiki_id']}:{event['revision']['rev_id']}"
            if key in keys:
                found[key] = (event["revision"]["rev_parent_id"], event["page"]["page_title"])
    return found


def main():
    parser = argparse.ArgumentParser(description="Stratified sample of labeled edits.")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--scores", required=True, help="scores recording (for parent ids and titles)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--reverted", type=int, default=40, help="reverted edits per period and band")
    parser.add_argument("--kept", type=int, default=60, help="kept edits per period, risk 0.3-0.9")
    parser.add_argument("--kept-easy", type=int, default=40, help="kept edits per period, other bands")
    parser.add_argument("--top-factor", type=int, default=1,
                        help="take this many times more edits with risk above 0.7 (where alerts are decided)")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    with open(args.labels, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    known = [r for r in rows if r["label"] != "unknown"]

    sizes = {}
    for low, high in zip(BAND_EDGES, BAND_EDGES[1:]):
        band = f"{low}-{high}"
        factor = args.top_factor if low >= 0.7 else 1
        sizes[("reverted", band)] = factor * args.reverted
        sizes[("not_reverted", band)] = factor * (args.kept if low >= 0.3 and high <= 0.9 else args.kept_easy)
    sample = stratified_sample(known, sizes, args.seed)

    extra = parents_and_titles(args.scores, {r["key"] for r in sample})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in sample:
            parent, title = extra[row["key"]]
            f.write(json.dumps({**row, "parent_id": parent, "title": title}, ensure_ascii=False) + "\n")

    for period in ("early", "late"):
        part = [r for r in sample if r["period"] == period]
        print(f"{period}: {len(part)} edits ({sum(r['label'] == 'reverted' for r in part)} reverted), "
              f"standing for {sum(r['weight'] for r in part):,.0f} edits")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
