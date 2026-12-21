"""Phase 5, step 7: test the alert rule on new data, with every setting fixed in advance.

    python confirm.py freeze --judged out/cloud/gemini-*.jsonl --sample out/judge/sample.jsonl --rule examples/alert_rule.json
    python confirm.py test --judged out/sunday/gemini-*.jsonl --sample out/sunday/sample.jsonl \
        --rule examples/alert_rule.json --out out/sunday/confirm

The rule: an LLM reads only edits with more than a certain risk, its probability is combined
with Wikimedia's score, and a high combined score is an alert. It was found by exploring the
first recording, so that recording can't also prove it.

"freeze" learns the rule on the first recording's early hours and writes it to a small file:
how to combine the scores and where to cut. "test" applies the file to a recording it has
never seen, and changes nothing. Commit the file between the two steps: then anyone can
check that the rule came first.
"""

import argparse
import json
import math
import random
from collections import defaultdict

from judge_eval import (alert_precision_recall, compare_ranking, fit_combination, load_judged, logit, reweight,
                        strictest_cut)

FLOOR = 0.7                             # half the tokens of 0.5 for nearly the same gain, see judge_eval.py
TARGETS = (0.2, 0.3, 0.4, 0.5)
CLAIM = ("At the 30% setting, the rule is more precise than Wikimedia's score alone "
         "(the 95% range of the gain is above 0) and catches at least as many reverts.")


def combine(rule, row):
    b = rule["combine"]
    return 1 / (1 + math.exp(-(b["constant"] + b["wikimedia"] * logit(row["risk"]) + b["llm"] * logit(row["llm_probability"]))))


def rule_alert(rule, cut):
    return lambda r: r["risk"] > rule["floor"] and r["combined"] > cut


def risk_alert(cut):
    return lambda r: r["risk"] > cut


def freeze(rows):
    """Learn the rule from these rows only."""
    constant, wikimedia, llm = fit_combination(rows).b
    rule = {"claim": CLAIM, "judge": rows[0]["llm_model"], "floor": FLOOR,
            "combine": {"constant": constant, "wikimedia": wikimedia, "llm": llm}, "cuts": []}
    rows = [{**r, "combined": combine(rule, r)} for r in rows]
    for target in TARGETS:
        rule["cuts"].append({"recall_target": target,
                             "combined": strictest_cut(rows, "combined", lambda c: rule_alert(rule, c), target),
                             "risk": strictest_cut(rows, "risk", risk_alert, target)})
    return rule


def test(rows, rule, rounds=1000, seed=7):
    """Apply a frozen rule. Nothing is chosen here."""
    rows = [{**r, "combined": combine(rule, r)} for r in rows]
    total = sum(r["weight"] for r in rows)
    read = [r for r in rows if r["risk"] > rule["floor"]]
    report = {"claim": rule["claim"], "judge": rule["judge"], "edits_judged": len(rows), "edits_described": round(total),
              "auc_llm_vs_wikimedia": compare_ranking(rows, "llm_probability", "risk"),
              "auc_combined_vs_wikimedia": compare_ranking(rows, "combined", "risk"),
              "llm_reads_share": sum(r["weight"] for r in read) / total,
              "tokens_per_1000_edits": round(1000 * sum(r["weight"] * r["llm_usage"].get("total", 0) for r in read) / total),
              "levels": []}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["period"], r["band"], r["label"])].append(r)
    for cuts in rule["cuts"]:
        ours, theirs = rule_alert(rule, cuts["combined"]), risk_alert(cuts["risk"])
        rng, gains = random.Random(seed), []
        for _ in range(rounds):
            again = [rng.choice(g) for g in groups.values() for _ in g]
            (p1, r1), (p2, r2) = alert_precision_recall(again, ours), alert_precision_recall(again, theirs)
            gains.append((p1 - p2, r1 - r2))
        (p1, r1), (p2, r2) = alert_precision_recall(rows, ours), alert_precision_recall(rows, theirs)
        precision, recall = (sorted(g[i] for g in gains) for i in (0, 1))
        low, high = int(0.025 * rounds), int(0.975 * rounds)
        report["levels"].append({"recall_target": cuts["recall_target"], "rule": (p1, r1), "wikimedia": (p2, r2),
                                 "precision_gain": p1 - p2, "precision_gain_95": (precision[low], precision[high]),
                                 "recall_gain": r1 - r2, "recall_gain_95": (recall[low], recall[high])})
    at_30 = next(v for v in report["levels"] if v["recall_target"] == 0.3)
    report["claim_holds"] = at_30["precision_gain_95"][0] > 0 and at_30["recall_gain"] >= 0
    return report


def render(report):
    def pct(x):
        return f"{100 * x:.1f}%"

    def gain(value, limits):
        return f"{100 * value:+.1f} ({100 * limits[0]:+.1f} to {100 * limits[1]:+.1f})"

    a, b = report["auc_llm_vs_wikimedia"], report["auc_combined_vs_wikimedia"]
    lines = [f"Claim, fixed before this data was seen: {report['claim']}",
             f"**The claim {'holds' if report['claim_holds'] else 'does NOT hold'}** on {report['edits_judged']} new edits "
             f"that stand for {report['edits_described']:,}.", "",
             f"Ranking quality (AUC): Wikimedia {b['theirs']}, {report['judge']} {a['ours']}, both combined {b['ours']} "
             f"(combined minus Wikimedia: {b['gain']:+.3f}, 95% range {b['gain_95'][0]:+.3f} to {b['gain_95'][1]:+.3f}).",
             f"The LLM reads {pct(report['llm_reads_share'])} of edits, {report['tokens_per_1000_edits']:,} tokens per 1,000 edits.", "",
             "| Setting (recall aimed for on the first recording) | Rule: precision / recall | Wikimedia alone "
             "| Precision gain, points (95% range) | Recall gain, points (95% range) |", "|---:|---|---|---|---|"]
    for v in report["levels"]:
        lines.append(f"| {100 * v['recall_target']:.0f}% | {pct(v['rule'][0])} / {pct(v['rule'][1])} "
                     f"| {pct(v['wikimedia'][0])} / {pct(v['wikimedia'][1])} | {gain(v['precision_gain'], v['precision_gain_95'])} "
                     f"| {gain(v['recall_gain'], v['recall_gain_95'])} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Fix an alert rule on one recording, then test it on another.")
    parser.add_argument("step", choices=["freeze", "test"])
    parser.add_argument("--judged", required=True, nargs="+")
    parser.add_argument("--sample", required=True)
    parser.add_argument("--rule", required=True)
    parser.add_argument("--out", help="for test: also write <out>.json and <out>.md")
    args = parser.parse_args()
    with open(args.sample, encoding="utf-8") as f:
        sample = [json.loads(line) for line in f if line.strip()]
    rows = reweight(load_judged(args.judged), sample)
    if args.step == "freeze":
        rule = freeze([r for r in rows if r["period"] == "early"])
        with open(args.rule, "w", encoding="utf-8") as f:
            json.dump(rule, f, indent=1)
        print(json.dumps(rule, indent=1))
        return
    with open(args.rule, encoding="utf-8") as f:
        rule = json.load(f)
    if {r["llm_model"] for r in rows} != {rule["judge"]}:
        parser.error(f"the rule was fixed for {rule['judge']}, but these edits were judged by another model")
    report = test(rows, rule)
    text = render(report)
    if args.out:
        with open(args.out + ".json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        with open(args.out + ".md", "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
