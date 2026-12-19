"""Phase 3 tests: one made-up scenario, checked by all three implementations.

Window N = 1 hour. The recording "covers" 09:00-13:00 UTC.

  edit  edit time  risk  what happens                              expected
  A     10:00      0.8   new revert 10:05, a repeat tag 10:06       reverted, 5 min
  B     10:00      0.2   new revert at exactly 11:00 (deadline)     reverted, 60 min
  C     10:15      0.7   new revert 11:16, after the deadline       not_reverted
  D     10:30      0.5   an unrelated tag 10:35                     not_reverted
  E     12:30      0.9   nothing; deadline 13:30 is after coverage  unknown
  I     12:40      0.9   revert 12:45, but deadline 13:40 is after  unknown (not "reverted": censoring)
                         coverage
  F     10:40      0.6   revert 10:41 (may arrive before the score) reverted, 1 min
  G     08:00      -     revert 10:10 but never scored              no output (orphan)
  H     10:00      0.3   frwiki, same rev id as A, no tag           not_reverted
"""

import json

import apache_beam as beam
from apache_beam.testing.test_pipeline import TestPipeline as BeamTestPipeline
from apache_beam.testing.util import assert_that, equal_to

from labels import is_new_revert, label_edit, to_epoch
from label_pipelines import build_bounded, build_streaming
from label_reference import reference_labels

HOURS = 1
COVERAGE = (to_epoch("2026-12-18T09:00:00Z"), to_epoch("2026-12-18T13:00:00Z"))


def score(wiki, rev, edit_hhmm, risk, published_hhmmss):
    return {"meta": {"dt": f"2026-12-18T{published_hhmmss}Z"}, "wiki_id": wiki,
            "revision": {"rev_id": rev, "rev_dt": f"2026-12-18T{edit_hhmm}:00Z"},
            "predicted_classification": {"probabilities": {"true": risk}}}


def tag(wiki, rev, edit_hhmm, at_hhmm, tags, prior):
    return {"meta": {"dt": f"2026-12-18T{at_hhmm}:00Z"}, "database": wiki, "rev_id": rev,
            "rev_timestamp": f"2026-12-18T{edit_hhmm}:00Z",
            "tags": tags, "prior_state": {"tags": prior}}


SCORES = [
    score("enwiki", 1, "10:00", 0.8, "10:00:02"),   # A
    score("enwiki", 2, "10:00", 0.2, "10:00:03"),   # B
    score("frwiki", 1, "10:00", 0.3, "10:00:04"),   # H
    score("enwiki", 3, "10:15", 0.7, "10:15:02"),   # C
    score("enwiki", 4, "10:30", 0.5, "10:30:02"),   # D
    score("enwiki", 6, "10:40", 0.6, "10:42:00"),   # F (published after its revert)
    score("enwiki", 5, "12:30", 0.9, "12:30:02"),   # E
    score("enwiki", 7, "12:40", 0.9, "12:40:02"),   # I
]
TAGS = [
    tag("enwiki", 1, "10:00", "10:05", ["mw-reverted"], []),                   # A: new revert
    tag("enwiki", 1, "10:00", "10:06", ["mw-reverted", "x"], ["mw-reverted"]),  # A: not new
    tag("enwiki", 999, "08:00", "10:10", ["mw-reverted"], []),                 # G: orphan
    tag("enwiki", 4, "10:30", "10:35", ["mobile edit"], []),                   # D: unrelated
    tag("enwiki", 6, "10:40", "10:41", ["mw-reverted"], []),                   # F
    tag("enwiki", 2, "10:00", "11:00", ["mw-reverted"], []),                   # B: at deadline
    tag("enwiki", 3, "10:15", "11:16", ["mw-reverted"], []),                   # C: too late
    tag("enwiki", 7, "12:40", "12:45", ["mw-reverted"], []),                   # I: censored
]
EXPECTED_ENWIKI = [
    ("enwiki:1", "reverted", 5.0),
    ("enwiki:2", "reverted", 60.0),
    ("enwiki:3", "not_reverted", None),
    ("enwiki:4", "not_reverted", None),
    ("enwiki:5", "unknown", None),
    ("enwiki:6", "reverted", 1.0),
    ("enwiki:7", "unknown", None),
]
EXPECTED_ALL = EXPECTED_ENWIKI + [("frwiki:1", "not_reverted", None)]


def summary(row):
    return row["key"], row["label"], row["minutes_to_revert"]


def write_recording(path, events):
    with open(path, "w", encoding="utf-8") as f:
        for i, event in enumerate(events):
            f.write(json.dumps({"id": f"id-{i}", "event": event}) + "\n")


# ------------------------------------------------------------- the rules

def test_new_revert_rule():
    assert is_new_revert({"tags": ["mw-reverted"], "prior_state": {"tags": []}})
    assert not is_new_revert({"tags": ["mw-reverted"], "prior_state": {"tags": ["mw-reverted"]}})
    assert not is_new_revert({"tags": [], "prior_state": {"tags": ["mw-reverted"]}})
    assert not is_new_revert({"tags": ["mobile edit"], "prior_state": {"tags": []}})
    assert is_new_revert({"tags": ["mw-reverted"]})            # no prior_state at all


def test_deadline_is_inclusive():
    s = {"key": "k", "wiki": "w", "rev_id": 1, "risk": 0.5, "edit_time": 0.0}
    assert label_edit(s, 3600.0, hours=1)["label"] == "reverted"
    assert label_edit(s, 3600.001, hours=1)["label"] == "not_reverted"


# ------------------------------------------------------------- step 1

def test_reference_labels():
    rows = reference_labels(SCORES, TAGS, HOURS, COVERAGE)
    assert sorted(map(summary, rows)) == sorted(EXPECTED_ALL)


def test_reference_ignores_order_and_duplicates():
    rows = reference_labels(list(reversed(SCORES)) * 2, list(reversed(TAGS)) * 2, HOURS, COVERAGE)
    assert sorted(map(summary, rows)) == sorted(EXPECTED_ALL)


# ------------------------------------------------------------- step 2

def test_bounded_pipeline(tmp_path):
    scores_file, tags_file = tmp_path / "s.jsonl", tmp_path / "t.jsonl"
    write_recording(scores_file, SCORES)
    write_recording(tags_file, TAGS)
    with BeamTestPipeline() as p:
        rows = build_bounded(p, str(scores_file), str(tags_file), HOURS, COVERAGE)
        assert_that(rows | beam.Map(summary), equal_to(EXPECTED_ALL))


# ------------------------------------------------------------- step 3

def test_streaming_pipeline_replay(tmp_path):
    # The source keeps one wiki (enwiki by default), so H is not expected here.
    scores_file, tags_file = tmp_path / "s.jsonl", tmp_path / "t.jsonl"
    write_recording(scores_file, SCORES)
    write_recording(tags_file, TAGS + TAGS[:2])        # repeated rows must not double-count
    with BeamTestPipeline() as p:
        rows = build_streaming(p, HOURS, COVERAGE, str(scores_file), str(tags_file))
        assert_that(rows | beam.Map(summary), equal_to(EXPECTED_ENWIKI))
