"""Phase 4 tests: the counting math by hand, the pipeline's cleanup, and the demo."""

import apache_beam as beam
from apache_beam.testing.test_pipeline import TestPipeline as BeamTestPipeline
from apache_beam.testing.util import assert_that, equal_to

from evaluate import ConfusionCounts, build_evaluation


def row(key, risk, label, hour="10", minutes=None, wiki="enwiki"):
    return {"key": key, "wiki": wiki, "rev_id": 0, "risk": risk, "label": label,
            "edit_time": f"2026-12-18T{hour}:15:00Z", "minutes_to_revert": minutes}


# Worked by hand (threshold 0.5, alert when risk > 0.5):
#   a 0.8 reverted     -> alert, positive  -> TP
#   b 0.2 reverted     -> no alert, pos.   -> FN
#   c 0.7 not_reverted -> alert, negative  -> FP
#   d 0.5 not_reverted -> 0.5 is NOT > 0.5 -> TN
# precision = TP / (TP + FP) = 1/2, recall = TP / (TP + FN) = 1/2
HAND = [row("a", 0.8, "reverted", minutes=5.0), row("b", 0.2, "reverted", minutes=60.0),
        row("c", 0.7, "not_reverted"), row("d", 0.5, "not_reverted")]


def combine(rows, thresholds=(0.5,)):
    fn = ConfusionCounts(thresholds)
    return fn.extract_output(fn.merge_accumulators(
        [fn.add_input(fn.create_accumulator(), r) for r in rows]))   # one row per piece, then merge


def test_counts_match_hand_calculation():
    out = combine(HAND)
    t = out["thresholds"][0]
    assert (out["edits"], out["reverted"]) == (4, 2)
    assert (t["tp"], t["fp"], t["fn"], t["tn"]) == (1, 1, 1, 1)
    assert (t["precision"], t["recall"]) == (0.5, 0.5)


def test_no_alerts_means_precision_is_undefined():
    t = combine(HAND, thresholds=(0.95,))["thresholds"][0]
    assert t["alerts"] == 0 and t["precision"] is None and t["recall"] == 0.0


def test_pipeline_drops_duplicates_and_unknowns_and_splits_hours():
    rows = HAND + [HAND[0],                                   # a duplicate row of "a"
                   row("e", 0.9, "unknown"),                  # unknown: left out
                   row("f", 0.9, "reverted", hour="11", minutes=2.0)]
    with BeamTestPipeline() as p:
        results = build_evaluation(p | beam.Create(rows), thresholds=(0.5,))
        summary = results | beam.Map(lambda r: (r["kind"], r.get("hour") or r.get("wiki"),
                                                r.get("edits"), r.get("reverted")))
        assert_that(summary, equal_to([
            ("overall", None, 5, 3),
            ("wiki", "enwiki", 5, 3),
            ("hour", "2026-12-18 10:00", 4, 2),
            ("hour", "2026-12-18 11:00", 1, 1),
            ("delays", None, None, None),
        ]))


def test_demo_agrees_with_plain_python(tmp_path):
    """Independent check: the demo's Beam numbers vs. plain loops on the same files."""
    import demo
    from label_reference import read_events, reference_labels
    from labels import coverage_of
    labels = reference_labels(read_events(demo.SCORES), read_events(demo.TAGS), 1,
                              coverage_of(demo.SCORES, demo.TAGS))
    known = [r for r in labels if r["label"] != "unknown"]
    reverted = [r for r in known if r["label"] == "reverted"]
    tp = sum(1 for r in reverted if r["risk"] > 0.5)
    alerts = sum(1 for r in known if r["risk"] > 0.5)

    results, _ = demo.run(out_prefix=str(tmp_path / "demo"))
    overall = next(r for r in results if r["kind"] == "overall")
    t = overall["thresholds"][0]
    assert len(known) > 100 and len(reverted) > 5          # the fixture really exercises the rules
    assert (overall["edits"], overall["reverted"], t["alerts"], t["tp"]) == \
        (len(known), len(reverted), alerts, tp)


def test_demo_reproduces_expected_results(tmp_path):
    import demo
    results, _ = demo.run(out_prefix=str(tmp_path / "demo"))
    import json
    with open(demo.EXPECTED, encoding="utf-8") as f:
        expected = [json.loads(line) for line in f if line.strip()]
    assert results == expected
