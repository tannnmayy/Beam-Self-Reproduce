"""Phase 5, step 5: how many tokens a run really used, and how many Beam could show.

    python token_report.py --meter out/judge/proxy.jsonl --runs out/judge/main out/judge/overload

Three levels, measured on the same run:
  A  provider truth: every answer the model server gave, counted by token_proxy.py,
     including answers the pipeline later threw away
  B  what your code sees: the token counts inside the results you received
  C  what Beam shows: the metrics Beam keeps for the run
A - B is waste: tokens the server produced that gave no result. Two causes:
  * a batch was retried, and the answers that had already arrived were thrown away;
  * an answer arrived but couldn't be used, for example cut off at the token limit.
"""

import argparse
import json
from collections import Counter

INTERESTING = ("num_inferences", "failed_batches_counter", "requests", "failures",
               "inference_batch_latency_micro_secs", "request_latency_ms")


def load_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def add_tokens(rows):
    total = dict.fromkeys(("prompt", "completion", "reasoning", "total"), 0)
    for usage in rows:
        for kind in total:
            total[kind] += (usage or {}).get(kind) or 0
    return total


def report_run(prefix, meter_rows, price_in=0.0, price_out=0.0):
    with open(prefix + ".run.json", encoding="utf-8") as f:
        settings = json.load(f)
    mine = [r for r in meter_rows if r["experiment"] == settings["experiment"]]
    answered = [r for r in mine if r["status"] == 200]
    judged = load_lines(prefix + ".jsonl")
    with open(prefix + ".metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    level_a, level_b = add_tokens(r["usage"] for r in answered), add_tokens(r["llm_usage"] for r in judged)
    busy = sum(r["ms"] for r in answered) / 1000
    wasted = level_a["total"] - level_b["total"]
    return {
        "run": prefix, "experiment": settings["experiment"], "engine": settings["engine"], "model": settings["model"],
        "thinking": settings["thinking"], "note": settings.get("note", ""),
        "requests": len(mine), "answered": len(answered),
        "failed": dict(Counter(f"{r['status']}{' (injected)' if r['source'] == 'injected' else ''}"
                               for r in mine if r["status"] != 200)),
        "answers_nobody_waited_for": sum(r["client_gone"] for r in mine),
        # An answer that used up the whole limit was cut off (None: the run didn't record its limit).
        "answers_cut_off": sum((r["usage"] or {}).get("completion", 0) >= settings["max_tokens"] for r in answered)
                           if settings.get("max_tokens") else None,
        "judged": len(judged), "errors": len(load_lines(prefix + ".errors.jsonl")),
        "A_tokens": level_a, "B_tokens": level_b,
        "wasted_tokens": wasted, "wasted_share": round(wasted / level_a["total"], 4) if level_a["total"] else 0.0,
        "tokens_per_judged_edit_A": round(level_a["total"] / len(judged), 1) if judged else None,
        "completion_tokens_per_second": round(level_a["completion"] / busy, 1) if busy else None,
        "cost_dollars_A": round(level_a["prompt"] / 1e6 * price_in + level_a["completion"] / 1e6 * price_out, 4),
        "C_token_metrics": [m["name"] for m in metrics if "token" in m["name"].lower() or "usage" in m["name"].lower()],
        "C_metrics": {m["name"]: m.get("value", m.get("sum")) for m in metrics if m["name"] in INTERESTING},
    }


def render(reports):
    lines = ["| Run | Requests (answered) | A: tokens on the wire | B: tokens your code sees | Wasted | C: Beam's token metrics |",
             "|---|---:|---:|---:|---:|---|"]
    for r in reports:
        failed = ", ".join(f"{k}: {v}" for k, v in r["failed"].items())
        lines.append(f"| {r['experiment']} ({r['engine']}{', thinking' if r['thinking'] else ''}) "
                     f"| {r['requests']} ({r['answered']}{'; failed ' + failed if failed else ''}) "
                     f"| {r['A_tokens']['total']:,} | {r['B_tokens']['total']:,} "
                     f"| {r['wasted_tokens']:,} ({100 * r['wasted_share']:.1f}%) "
                     f"| {', '.join(r['C_token_metrics']) or 'none'} |")
    lines.append("")
    for r in reports:
        lines.append(f"- **{r['experiment']}**: {r['judged']} edits judged, {r['errors']} without a usable answer; "
                     f"{r['tokens_per_judged_edit_A']} tokens per judged edit; "
                     f"{r['completion_tokens_per_second']} output tokens per second of model time; "
                     f"{r['answers_nobody_waited_for']} answers finished after the caller gave up"
                     + (f"; {r['answers_cut_off']} cut off at the token limit" if r["answers_cut_off"] is not None else "") + ". "
                     f"Beam's own metrics: {r['C_metrics'] or 'none for inference'}."
                     + (f" Note: {r['note']}." if r["note"] else ""))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Compare real, visible and Beam-reported tokens.")
    parser.add_argument("--meter", required=True, nargs="+")
    parser.add_argument("--runs", required=True, nargs="+", help="output prefixes of judge.py runs")
    parser.add_argument("--price-in", type=float, default=0.0, help="dollars per million prompt tokens")
    parser.add_argument("--price-out", type=float, default=0.0, help="dollars per million output tokens")
    parser.add_argument("--out", help="also write <out>.json and <out>.md")
    args = parser.parse_args()
    meter_rows = [row for path in args.meter for row in load_lines(path)]
    reports = [report_run(run, meter_rows, args.price_in, args.price_out) for run in args.runs]
    text = render(reports)
    if args.out:
        with open(args.out + ".json", "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=1)
        with open(args.out + ".md", "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
