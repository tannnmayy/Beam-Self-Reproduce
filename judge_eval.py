"""Phase 5, step 4: how good is the LLM judge, and what does each token buy?

    python judge_eval.py --judged out/judge/main.jsonl --out out/judge/report

Compares three ways to raise an alert, all on the same sampled edits (weighted,
so the numbers describe every edit, not just the sample):
  wikimedia   alert when Wikimedia's risk > a threshold (no LLM)
  llm         alert when the LLM's probability > a threshold (LLM reads every edit)
  cascade     Wikimedia decides the clear cases; the LLM reads only the unclear
              middle (low < risk <= high). risk > high is always an alert.

The report also has an exploratory part (added after seeing the main result, so
it still needs confirming on a new recording):
  * in which risk bands the LLM ranks edits better than Wikimedia's score;
  * a cascade that COMBINES both scores for edits above a risk floor, compared
    with Wikimedia at several recall levels;
  * the same cascade with fewer edits read: what each token budget buys.

With --versus, it also compares this judge with another one on the edits both judged.

Fairness rules:
  * thresholds and ranges are chosen on the EARLY hours only, then scored once
    on the LATE hours;
  * every method must catch at least as many reverts (recall) as Wikimedia's
    usual alert (risk > 0.5) does in the early hours. Among settings that do,
    we pick the most precise.
"""

import argparse
import json
import math
import random
from collections import defaultdict

from evaluate import ConfusionCounts

RANGES = ((0.3, 0.7), (0.3, 0.9), (0.5, 0.7), (0.5, 0.9), (0.7, 0.9))
FLOORS = (0.5, 0.7, 0.9)        # combined cascade: the LLM reads only edits with more risk than this


def reweight(judged, sample):
    """Some sampled edits have no verdict (hidden by Wikipedia, or an unusable
    answer). Within each group, the judged edits then stand for the missing ones."""
    totals, counts = defaultdict(float), defaultdict(int)
    for r in sample:
        totals[(r["period"], r["band"], r["label"])] += r["weight"]
    for r in judged:
        counts[(r["period"], r["band"], r["label"])] += 1
    return [{**r, "weight": totals[g] / counts[g]} for r in judged
            for g in [(r["period"], r["band"], r["label"])]]


def scored(rows, method, setting):
    """Turn one method and setting into 0/1 scores, so one counter handles all."""
    if method == "cascade":
        low, high, cut = setting
        return [{**r, "risk": float(r["risk"] > high or (low < r["risk"] <= high and r["llm_probability"] > cut))}
                for r in rows]
    key = "risk" if method == "wikimedia" else "llm_probability"
    return [{**r, "risk": float(r[key] > setting)} for r in rows]


def precision_recall(rows, method, setting):
    counter = ConfusionCounts((0.5,))
    acc = counter.create_accumulator()
    for row in scored(rows, method, setting):
        acc = counter.add_input(acc, row)
    t = counter.extract_output(acc)["thresholds"][0]
    return t["precision"], t["recall"]


def candidates(rows, method):
    if method == "wikimedia":
        return [round(i / 100, 2) for i in range(5, 100)]
    if method == "llm":
        return sorted({r["llm_probability"] for r in rows})
    cuts = sorted({r["llm_probability"] for r in rows})
    return [(low, high, cut) for low, high in RANGES for cut in cuts]


def choose(rows, method, min_recall):
    """The most precise setting whose recall is at least min_recall (or None)."""
    best = None
    for setting in candidates(rows, method):
        precision, recall = precision_recall(rows, method, setting)
        if precision is not None and recall is not None and recall >= min_recall:
            if best is None or precision > best[1]:
                best = (setting, precision, recall)
    return best


def share_and_tokens(rows, method, setting):
    """Share of all edits the LLM reads, and tokens per 1,000 edits."""
    if method == "wikimedia":
        return 0.0, 0.0
    read = [r for r in rows if method == "llm" or setting[0] < r["risk"] <= setting[1]]
    total = sum(r["weight"] for r in rows)
    share = sum(r["weight"] for r in read) / total
    tokens = sum(r["weight"] * (r["llm_usage"].get("total") or 0) for r in read) / total
    return share, 1000 * tokens


def bootstrap(rows, method, setting, rounds=400, seed=1):
    """95% ranges: re-draw the sample inside each group many times."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["period"], r["band"], r["label"])].append(r)
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        again = [rng.choice(g) for g in groups.values() for _ in g]
        values.append(precision_recall(again, method, setting))
    out = []
    for i in (0, 1):
        v = sorted(x[i] for x in values if x[i] is not None)
        out.append((v[int(0.025 * len(v))], v[int(0.975 * len(v))]) if v else (None, None))
    return out


def calibration(rows, key, edges=(0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001)):
    """Per score bin: the average stated probability and the real revert share."""
    out = []
    for low, high in zip(edges, edges[1:]):
        part = [r for r in rows if low <= r[key] < high]
        weight = sum(r["weight"] for r in part)
        if not weight:
            continue
        out.append({"bin": f"{low:.1f}-{min(high, 1):.1f}", "edits": round(weight), "sampled": len(part),
                    "said": round(sum(r["weight"] * r[key] for r in part) / weight, 3),
                    "true": round(sum(r["weight"] * (r["label"] == "reverted") for r in part) / weight, 3)})
    return out


def ranking(rows, key):
    """Weighted AUC: the chance a random reverted edit outranks a random kept one."""
    points = sorted((r[key], r["label"] == "reverted", r["weight"]) for r in rows)
    kept_below = same_kept = win = 0.0
    reverted_total = sum(w for _, y, w in points if y)
    kept_total = sum(w for _, y, w in points if not y)
    i = 0
    while i < len(points):
        j = i
        same_reverted = same_kept = 0.0
        while j < len(points) and points[j][0] == points[i][0]:
            same_reverted += points[j][2] if points[j][1] else 0
            same_kept += 0 if points[j][1] else points[j][2]
            j += 1
        win += same_reverted * (kept_below + 0.5 * same_kept)
        kept_below += same_kept
        i = j
    return win / (reverted_total * kept_total)


def compare_ranking(rows, ours, theirs, rounds=300, seed=3):
    """How well two scores rank the same edits (AUC), and the 95% range of the
    difference. A range that includes 0 means: not proven."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["period"], r["band"], r["label"])].append(r)
    rng, gains = random.Random(seed), []
    for _ in range(rounds):
        again = [rng.choice(g) for g in groups.values() for _ in g]
        gains.append(ranking(again, ours) - ranking(again, theirs))
    gains.sort()
    a, b = ranking(rows, ours), ranking(rows, theirs)
    return {"sampled": len(rows), "ours": round(a, 3), "theirs": round(b, 3), "gain": round(a - b, 3),
            "gain_95": (round(gains[int(0.025 * rounds)], 3), round(gains[int(0.975 * rounds)], 3))}


def ranking_by_band(rows, rounds=300, seed=3):
    """Where does the LLM know more than Wikimedia's score? One comparison per risk band."""
    out = []
    for band in sorted({r["band"] for r in rows}):
        part = [r for r in rows if r["band"] == band]
        if len({r["label"] for r in part}) == 2:     # ranking needs both outcomes
            c = compare_ranking(part, "llm_probability", "risk", rounds, seed)
            out.append({"band": band, "sampled": c["sampled"], "llm": c["ours"], "wikimedia": c["theirs"],
                        "gain": c["gain"], "gain_95": c["gain_95"]})
    return out


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def fit_combination(rows, steps=4000, rate=0.3):
    """Weigh the two scores into one (logistic regression), on these rows only.

    Returns a function: row -> combined score between 0 and 1.
    """
    points = [((1.0, logit(r["risk"]), logit(r["llm_probability"])), r["label"] == "reverted", r["weight"]) for r in rows]
    mean = sum(w for _, _, w in points) / len(points)
    b = [0.0, 0.0, 0.0]
    for _ in range(steps):
        slope = [0.0, 0.0, 0.0]
        for x, y, w in points:
            guess = 1 / (1 + math.exp(-sum(bi * xi for bi, xi in zip(b, x))))
            for j in range(3):
                slope[j] += w / mean * (guess - y) * x[j]
        b = [bi - rate * g / len(points) for bi, g in zip(b, slope)]
    combined = lambda r: 1 / (1 + math.exp(-(b[0] + b[1] * logit(r["risk"]) + b[2] * logit(r["llm_probability"]))))  # noqa: E731
    combined.b = b
    combined.weights = {"wikimedia": round(b[1], 3), "llm": round(b[2], 3)}
    return combined


def alert_precision_recall(rows, alert):
    alerts = sum(r["weight"] for r in rows if alert(r))
    caught = sum(r["weight"] for r in rows if alert(r) and r["label"] == "reverted")
    reverted = sum(r["weight"] for r in rows if r["label"] == "reverted")
    return (caught / alerts if alerts else 0.0), caught / reverted


def strictest_cut(rows, key, alert, recall):
    """The highest cut at which alert(cut) still catches this share of the reverts."""
    return next(c for c in sorted({r[key] for r in rows} | {0.0}, reverse=True)
                if alert_precision_recall(rows, alert(c))[1] >= recall)


def combined_cascade(early, late, floor=0.5, targets=(0.2, 0.3, 0.4, 0.5), rounds=600, seed=5):
    """Exploratory: the LLM reads edits with risk > floor; alert when the "combined" score is high."""
    total = sum(r["weight"] for r in late)
    read = [r for r in late if r["risk"] > floor]
    reachable = alert_precision_recall(early, lambda r: r["risk"] > floor)[1]
    out = {"floor": floor, "llm_reads_share": round(sum(r["weight"] for r in read) / total, 4),
           "tokens_per_1000_edits": round(1000 * sum(r["weight"] * (r["llm_usage"].get("total") or 0) for r in read) / total),
           "levels": []}

    def cascade_alert(cut):
        return lambda r: r["risk"] > floor and r["combined"] > cut

    def wikimedia_alert(cut):
        return lambda r: r["risk"] > cut

    for target in targets:
        if target > reachable:
            continue                                 # too many reverts are below the floor
        cuts = [strictest_cut(early, "combined", cascade_alert, target), strictest_cut(early, "risk", wikimedia_alert, target)]
        alerts = (cascade_alert(cuts[0]), wikimedia_alert(cuts[1]))
        ours, theirs = (alert_precision_recall(late, a) for a in alerts)
        groups = defaultdict(list)
        for r in late:
            groups[(r["band"], r["label"])].append(r)
        rng, gains = random.Random(seed), []
        for _ in range(rounds):
            again = [rng.choice(g) for g in groups.values() for _ in g]
            gains.append(alert_precision_recall(again, alerts[0])[0] - alert_precision_recall(again, alerts[1])[0])
        gains.sort()
        out["levels"].append({"recall_target": target, "cascade": ours, "wikimedia": theirs,
                              "precision_gain": ours[0] - theirs[0],
                              "gain_95": (gains[int(0.025 * rounds)], gains[int(0.975 * rounds)])})
    return out


def evaluate_methods(rows):
    early = [r for r in rows if r["period"] == "early"]
    late = [r for r in rows if r["period"] == "late"]
    target = precision_recall(early, "wikimedia", 0.5)[1]
    report = {"target_recall": round(target, 4),
              "edits_judged": len(rows),
              "auc": {"wikimedia": round(ranking(rows, "risk"), 3), "llm": round(ranking(rows, "llm_probability"), 3)},
              "wikimedia_usual_late": precision_recall(late, "wikimedia", 0.5),
              "methods": [], "calibration": {"llm": calibration(rows, "llm_probability"),
                                             "wikimedia": calibration(rows, "risk")},
              "curves_late": {method: [(s, *precision_recall(late, method, s)) for s in candidates(late, method)]
                              for method in ("wikimedia", "llm")}}
    for method in ("wikimedia", "llm", "cascade"):
        best = choose(early, method, target)
        if best is None:
            report["methods"].append({"method": method, "setting": None})
            continue
        setting, early_p, early_r = best
        late_p, late_r = precision_recall(late, method, setting)
        (p_low, p_high), (r_low, r_high) = bootstrap(late, method, setting)
        share, tokens = share_and_tokens(late, method, setting)
        report["methods"].append({
            "method": method, "setting": setting, "early_precision": early_p, "early_recall": early_r,
            "late_precision": late_p, "late_recall": late_r,
            "late_precision_95": (p_low, p_high), "late_recall_95": (r_low, r_high),
            "llm_reads_share": round(share, 4), "tokens_per_1000_edits": round(tokens)})
    combined = fit_combination(early)                # learned on the early hours only
    for r in rows:
        r["combined"] = combined(r)
    report["combined_weights"] = combined.weights
    report["combined"] = [combined_cascade(early, late, floor) for floor in FLOORS]
    report["bands"] = ranking_by_band(rows)
    return report


def render(report):
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    lines = [f"Judge: {report.get('model', 'unknown model')}.",
             f"Judged {report['edits_judged']} edits ({report.get('missing', 0)} more had no usable verdict; "
             f"re-weighted). Recall every method must reach (early hours): "
             f"{pct(report['target_recall'])}.",
             f"Ranking quality (AUC, 0.5 = guessing): Wikimedia {report['auc']['wikimedia']}, "
             f"LLM {report['auc']['llm']}.",
             *(f"Against {v['model']}, on the {v['sampled']} edits both judged: {v['ours']} vs {v['theirs']}, difference "
               f"{v['gain']:+.3f} (95% range {v['gain_95'][0]:+.3f} to {v['gain_95'][1]:+.3f})." for v in report.get("versus", [])), "",
             "| Method (chosen on early hours) | Setting | Precision, late (95% range) | Recall, late (95% range) "
             "| LLM reads | Tokens per 1,000 edits |", "|---|---|---|---|---:|---:|"]
    usual = report["wikimedia_usual_late"]
    lines.append(f"| Wikimedia, usual alert | risk > 0.5 | {pct(usual[0])} | {pct(usual[1])} | 0% | 0 |")
    for m in report["methods"]:
        if m["setting"] is None:
            lines.append(f"| {m['method']} | no setting reaches the recall | | | | |")
            continue
        s = m["setting"]
        text = (f"risk {s[0]}-{s[1]} read by the LLM, alert if > {s[2]:.2f}" if m["method"] == "cascade"
                else f"{'risk' if m['method'] == 'wikimedia' else 'LLM probability'} > {s:.3g}")
        (pl, ph), (rl, rh) = m["late_precision_95"], m["late_recall_95"]
        lines.append(f"| {m['method']} | {text} | {pct(m['late_precision'])} ({pct(pl)}–{pct(ph)}) "
                     f"| {pct(m['late_recall'])} ({pct(rl)}–{pct(rh)}) | {pct(m['llm_reads_share'])} "
                     f"| {m['tokens_per_1000_edits']:,} |")
    points = lambda v: f"{100 * v['precision_gain']:+.1f} ({100 * v['gain_95'][0]:+.1f} to {100 * v['gain_95'][1]:+.1f})"  # noqa: E731
    if report.get("bands"):
        lines += ["", "**Exploratory: where does the LLM know more?** (added after the main result, like the next two "
                      "tables) Ranking quality inside each risk band; a range that includes 0 is not proven.", "",
                  "| Risk band | Sampled | LLM | Wikimedia | Difference (95% range) |", "|---|---:|---:|---:|---|"]
        lines += [f"| {b['band']} | {b['sampled']} | {b['llm']:.2f} | {b['wikimedia']:.2f} "
                  f"| {b['gain']:+.2f} ({b['gain_95'][0]:+.2f} to {b['gain_95'][1]:+.2f}) |" for b in report["bands"]]
    if report.get("combined"):
        c = report["combined"][0]
        lines += ["", f"**Exploratory: combining both scores.** The LLM reads only edits with risk > {c['floor']}: "
                      f"{pct(c['llm_reads_share'])} of edits, {c['tokens_per_1000_edits']:,} tokens per 1,000 edits.", "",
                  "| Recall aimed for (early) | Cascade: precision / recall, late | Wikimedia alone "
                  "| Precision gain, points (95% range) |", "|---:|---|---|---|"]
        lines += [f"| {pct(v['recall_target'])} | {pct(v['cascade'][0])} / {pct(v['cascade'][1])} "
                  f"| {pct(v['wikimedia'][0])} / {pct(v['wikimedia'][1])} | {points(v)} |" for v in c["levels"]]
        targets = [v["recall_target"] for v in c["levels"]]
        lines += ["", "**Exploratory: what does each token budget buy?** Precision gain over Wikimedia alone, in points.", "",
                  "| LLM reads edits with | Share of edits | Tokens per 1,000 edits | "
                  + " | ".join(f"recall {t:.0%}" for t in targets) + " |", "|---|---:|---:|" + "---|" * len(targets)]
        for c in report["combined"]:
            levels = {v["recall_target"]: points(v) for v in c["levels"]}
            lines.append(f"| risk > {c['floor']} | {pct(c['llm_reads_share'])} | {c['tokens_per_1000_edits']:,} | "
                         + " | ".join(levels.get(t, "out of reach") for t in targets) + " |")
    lines += ["", "**Is the LLM's probability honest?** (stated vs. real revert share, all edits)", "",
              "| LLM said | Edits | Real revert share |", "|---|---:|---:|"]
    for b in report["calibration"]["llm"]:
        lines.append(f"| {b['bin']} (avg {b['said']}) | {b['edits']:,} | {pct(b['true'])} |")
    return "\n".join(lines) + "\n"


def load_judged(paths):
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if "llm_probability" in r]           # leave out .errors.jsonl rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate the LLM judge against Wikimedia's model.")
    parser.add_argument("--judged", required=True, nargs="+")
    parser.add_argument("--sample", required=True, help="the sample that was judged (to find missing edits)")
    parser.add_argument("--versus", nargs="+", help="judged files of another judge, to compare with")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = load_judged(args.judged)
    with open(args.sample, encoding="utf-8") as f:
        sample = [json.loads(line) for line in f if line.strip()]
    missing = len(sample) - len(rows)
    report = evaluate_methods(reweight(rows, sample))
    report["missing"], report["model"] = missing, rows[0].get("llm_model", "unknown model")
    if args.versus:
        others = {r["key"]: r for r in load_judged(args.versus)}
        both = reweight([{**r, "other": others[r["key"]]["llm_probability"]} for r in rows if r["key"] in others], sample)
        report["versus"] = [{"model": next(iter(others.values()))["llm_model"], **compare_ranking(both, "llm_probability", "other")}]
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    text = render(report)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
