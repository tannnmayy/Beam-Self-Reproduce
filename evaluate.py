"""Phase 4: turn labels into results (a Beam pipeline).

    python evaluate.py --labels out/labels_reference.jsonl --out out/results
    python evaluate.py --labels "out/labels_stream/*.jsonl" --out out/results_stream

Reads label rows (from Phase 3), drops duplicate rows, keeps edits whose
outcome is known, and computes, overall / per hour / per wiki:
  edits, reverted share, and for each risk threshold: alerts, TP, FP, FN, TN,
  precision and recall. Also the spread of revert delays.
Writes <out>.jsonl (machine-readable) and <out>.md (a table for the README).
"""

import argparse
import json
import logging

import apache_beam as beam
from apache_beam.metrics import Metrics
from apache_beam.options.pipeline_options import PipelineOptions
from apache_beam.transforms.stats import ApproximateQuantiles

THRESHOLDS = (0.5, 0.9)


class ConfusionCounts(beam.CombineFn):
    """Count TP / FP / FN / TN per threshold. Works in pieces, then merges.

    An edit is an ALERT when risk > threshold (strictly), and a POSITIVE
    when its label is "reverted". A row may carry a "weight" (Phase 5's
    sample does: one sampled edit then counts as many); without one it is 1.
    """

    def __init__(self, thresholds=THRESHOLDS):
        self.thresholds = tuple(thresholds)

    def create_accumulator(self):
        # [edits, positives, then (tp, fp, fn, tn) for each threshold]
        return [0, 0] + [0, 0, 0, 0] * len(self.thresholds)

    def add_input(self, acc, row):
        positive = row["label"] == "reverted"
        weight = row.get("weight", 1)
        acc[0] += weight
        acc[1] += weight * positive
        for i, t in enumerate(self.thresholds):
            alert = row["risk"] > t
            base = 2 + 4 * i
            acc[base + (0 if alert and positive else
                        1 if alert else
                        2 if positive else 3)] += weight
        return acc

    def merge_accumulators(self, accs):
        return [sum(values) for values in zip(*accs)]

    def extract_output(self, acc):
        edits, positives = acc[0], acc[1]
        out = {"edits": edits, "reverted": positives,
               "reverted_pct": round(100 * positives / edits, 2) if edits else None,
               "thresholds": []}
        for i, t in enumerate(self.thresholds):
            tp, fp, fn, tn = acc[2 + 4 * i: 6 + 4 * i]
            out["thresholds"].append({
                "threshold": t, "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(tp / (tp + fp), 4) if tp + fp else None,   # undefined: no alerts
                "recall": round(tp / (tp + fn), 4) if tp + fn else None,      # undefined: no positives
            })
        return out


class DropDuplicates(beam.DoFn):
    """(key, [rows...]) -> one row; counts the extra copies."""

    def __init__(self):
        self.removed = Metrics.counter("evaluate", "duplicate_rows_removed")

    def process(self, element):
        _, rows = element
        rows = list(rows)
        if len(rows) > 1:
            self.removed.inc(len(rows) - 1)
        yield rows[0]


def hour_of(edit_time):
    """'2026-12-18T17:23:26Z' -> '2026-12-18 17:00' (the hour the edit was made, UTC)."""
    return edit_time[:10] + " " + edit_time[11:13] + ":00"


def build_evaluation(labels, thresholds=THRESHOLDS):
    """labels: a PCollection of label dicts -> a PCollection of result dicts.

    Hours are grouped with a KEY (the hour as text), not with event-time
    windows. Windows depend on element timestamps; after an upstream
    GroupByKey (e.g. Phase 3's CoGroupByKey) the watermark is already at the
    end, so re-stamping rows with their older edit times makes them "late" and
    an hourly window would silently drop them. A key has no such trap.
    """
    known = (labels
             | "Key by edit" >> beam.Map(lambda r: (r["key"], r))
             | "Group copies" >> beam.GroupByKey()
             | "Drop duplicates" >> beam.ParDo(DropDuplicates())
             | "Known outcome only" >> beam.Filter(lambda r: r["label"] != "unknown"))

    per_hour = (known
                | "Key by hour" >> beam.Map(lambda r: (hour_of(r["edit_time"]), r))
                | "Per hour" >> beam.CombinePerKey(ConfusionCounts(thresholds))
                | "Tag hour" >> beam.Map(lambda kv: {"kind": "hour", "hour": kv[0], **kv[1]}))

    overall = (known
               | "Overall" >> beam.CombineGlobally(ConfusionCounts(thresholds))
               | "Tag overall" >> beam.Map(lambda r: {"kind": "overall", **r}))

    per_wiki = (known
                | "Key by wiki" >> beam.Map(lambda r: (r["wiki"], r))
                | "Per wiki" >> beam.CombinePerKey(ConfusionCounts(thresholds))
                | "Tag wiki" >> beam.Map(lambda kv: {"kind": "wiki", "wiki": kv[0], **kv[1]}))

    delays = (known
              | "Reverted only" >> beam.Filter(lambda r: r["label"] == "reverted")
              | "Delay minutes" >> beam.Map(lambda r: r["minutes_to_revert"])
              | "Delay spread" >> ApproximateQuantiles.Globally(5)
              | "Tag delays" >> beam.Map(lambda q: {
                  "kind": "delays", "quantiles_min": [round(x, 2) for x in q]}))

    return (overall, per_wiki, per_hour, delays) | "All results" >> beam.Flatten()


def render_markdown(results):
    """Result dicts -> a Markdown report (sorted, so it is stable)."""
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"

    lines = []
    overall = next(r for r in results if r["kind"] == "overall")
    lines.append(f"**Edits with a known outcome:** {overall['edits']:,}. "
                 f"**Reverted:** {overall['reverted']:,} ({overall['reverted_pct']}%).\n")
    lines.append("| Alert when risk > | Alerts | True pos. | False pos. | Missed | Precision | Recall |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for t in overall["thresholds"]:
        lines.append(f"| {t['threshold']} | {t['alerts']:,} | {t['tp']:,} | {t['fp']:,} | {t['fn']:,} "
                     f"| {pct(t['precision'])} | {pct(t['recall'])} |")
    hours = sorted((r for r in results if r["kind"] == "hour"), key=lambda r: r["hour"])
    if hours:
        first_t = hours[0]["thresholds"][0]["threshold"]
        lines.append(f"\n**Per hour of edit time (UTC), alerts at risk > {first_t}:**\n")
        lines.append("| Hour | Edits | Reverted | Precision | Recall |")
        lines.append("|---|---:|---:|---:|---:|")
        for h in hours:
            t = h["thresholds"][0]
            lines.append(f"| {h['hour']} | {h['edits']:,} | {h['reverted_pct']}% "
                         f"| {pct(t['precision'])} | {pct(t['recall'])} |")
    delays = [r for r in results if r["kind"] == "delays"]
    if delays:
        q = delays[0]["quantiles_min"]
        lines.append(f"\n**Minutes from edit to revert tag** (min / 25% / median / 75% / max): "
                     f"{' / '.join(str(x) for x in q)}")
    return "\n".join(lines) + "\n"


def write_results(rows_path, out_prefix):
    """Read <rows_path> (JSON lines), sort, write <out>.jsonl and <out>.md; return results."""
    with open(rows_path, encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    results.sort(key=lambda r: (r["kind"], r.get("hour", ""), r.get("wiki", "")))
    with open(out_prefix + ".jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    report = render_markdown(results)
    with open(out_prefix + ".md", "w", encoding="utf-8") as f:
        f.write(report)
    return results, report


def main():
    parser = argparse.ArgumentParser(description="Phase 4: results from labels.")
    parser.add_argument("--labels", required=True, help="label file(s); a glob pattern is fine")
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    parser.add_argument("--out", required=True, help="output prefix, e.g. out/results")
    args, beam_args = parser.parse_known_args()

    raw = args.out + ".raw.jsonl"
    with beam.Pipeline(options=PipelineOptions(beam_args)) as p:
        labels = (p
                  | "Read labels" >> beam.io.ReadFromText(args.labels)
                  | "Parse" >> beam.Map(json.loads))
        (build_evaluation(labels, args.thresholds)
         | "To JSON" >> beam.Map(json.dumps)
         | "Write" >> beam.io.WriteToText(raw, shard_name_template=""))
    _, report = write_results(raw, args.out)
    print(report)


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    main()
