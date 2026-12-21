# Result of examples/alert_rule.json on new data

English Wikipedia, Sunday 20 December 2026, 06:00 to 14:00 UTC. The rule was committed before any of these edits was
judged. Written by confirm.py on 22 December 2026.

Claim, fixed before this data was seen: At the 30% setting, the rule is more precise than Wikimedia's score alone (the 95% range of the gain is above 0) and catches at least as many reverts.
**The claim holds** on 811 new edits that stand for 22,578.

Ranking quality (AUC): Wikimedia 0.847, gemini-decision-2 0.826, both combined 0.89 (combined minus Wikimedia: +0.044, 95% range +0.028 to +0.058).
The LLM reads 14.3% of edits, 50,101 tokens per 1,000 edits.

| Setting (recall aimed for on the first recording) | Rule: precision / recall | Wikimedia alone | Precision gain, points (95% range) | Recall gain, points (95% range) |
|---:|---|---|---|---|
| 20% | 75.4% / 15.1% | 22.5% / 14.7% | +53.0 (+39.8 to +68.5) | +0.4 (-3.1 to +4.0) |
| 30% | 53.1% / 29.0% | 22.4% / 24.2% | +30.7 (+22.4 to +40.9) | +4.8 (+1.0 to +9.2) |
| 40% | 39.1% / 37.9% | 20.2% / 28.8% | +18.9 (+13.1 to +25.8) | +9.0 (+4.9 to +13.3) |
| 50% | 28.7% / 46.4% | 17.7% / 35.2% | +11.0 (+6.8 to +15.6) | +11.2 (+6.6 to +15.7) |
