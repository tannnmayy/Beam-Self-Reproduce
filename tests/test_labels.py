"""Phase 3 tests: one made-up scenario, checked by all three implementations,
then random recordings that all three must label the same way.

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
import random
import typing

import apache_beam as beam
import pytest
from apache_beam.options.pipeline_options import PipelineOptions
from apache_beam.testing.test_pipeline import TestPipeline as BeamTestPipeline
from apache_beam.testing.test_stream import TestStream as BeamTestStream
from apache_beam.testing.util import assert_that, equal_to
from apache_beam.transforms.window import FixedWindows, TimestampedValue

import compare_labels
from labels import is_new_revert, label_edit, to_epoch, to_iso
from label_pipelines import LabelEdits, build_bounded, build_streaming, tag_revert, tag_score
from label_reference import reference_labels

HOURS = 1
COVERAGE = (to_epoch("2026-12-18T09:00:00Z"), to_epoch("2026-12-18T13:00:00Z"))


def on_the_day(clock):
    """"10:05" or "10:05:30" -> a full timestamp."""
    return f"2026-12-18T{clock}{':00' if len(clock) == 5 else ''}Z"


def score(wiki, rev, edited, risk, published):
    return {"meta": {"dt": on_the_day(published)}, "wiki_id": wiki,
            "revision": {"rev_id": rev, "rev_dt": on_the_day(edited)},
            "predicted_classification": {"probabilities": {"true": risk}}}


def tag(wiki, rev, edited, tagged, tags, prior):
    return {"meta": {"dt": on_the_day(tagged)}, "database": wiki, "rev_id": rev,
            "rev_timestamp": on_the_day(edited),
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


# --------------------------------------------------------- any timing, same labels

def random_recording(seed, edits=60):
    """Invented edits with awkward timing: reverted just before, at or just after the deadline,
    before the score is published, twice, or never scored; edits outside the coverage; repeated rows.

    Both recordings are in time order, as the real streams are (the streaming pipeline relies on it).
    """
    rng = random.Random(seed)

    def clock(epoch):
        return to_iso(epoch)[11:19]

    scores, tags = [], []
    for rev in range(1, edits + 1):
        edited = COVERAGE[0] + 60 * rng.randint(-30, 270)            # 08:30-13:30; coverage is 09:00-13:00
        row = score("enwiki", rev, clock(edited), round(rng.random(), 3), clock(edited + rng.choice([1, 2, 65, 600])))
        scores += rng.choice([[row], [row], [row], [row, row], []])
        for delay in rng.choice([[], [], [5], [1800], [3599], [3600], [3601], [5000], [60, 1200], [3540, 3660]]):
            tags.append(tag("enwiki", rev, clock(edited), clock(edited + delay), ["mw-reverted"], []))
        if rng.random() < 0.3:                                       # a tag that has nothing to do with reverts
            tags.append(tag("enwiki", rev, clock(edited), clock(edited + rng.randint(1, 7200)), ["mobile edit"], []))
    return (sorted(scores, key=lambda e: e["meta"]["dt"]), sorted(tags, key=lambda e: e["meta"]["dt"]))


@pytest.mark.parametrize("seed", range(3))
def test_random_recordings_get_the_same_labels_everywhere(tmp_path, seed):
    scores, tags = random_recording(seed)
    expected = [summary(row) for row in reference_labels(scores, tags, HOURS, COVERAGE)]
    assert {label for _, label, _ in expected} == {"reverted", "not_reverted", "unknown"}
    scores_file, tags_file = tmp_path / "s.jsonl", tmp_path / "t.jsonl"
    write_recording(scores_file, scores)
    write_recording(tags_file, tags)
    with BeamTestPipeline() as p:
        rows = build_bounded(p, str(scores_file), str(tags_file), HOURS, COVERAGE)
        assert_that(rows | beam.Map(summary), equal_to(expected))
    with BeamTestPipeline() as p:
        rows = build_streaming(p, HOURS, COVERAGE, str(scores_file), str(tags_file))
        assert_that(rows | beam.Map(summary), equal_to(expected))


def arrive_out_of_order(seed, events):
    """(time, element) pairs as a stream where each one arrives up to 30 minutes late.

    The watermark stays honest: it only moves up to the oldest event still to come.
    """
    rng = random.Random(seed)
    arriving = sorted(events, key=lambda e: e[0] + rng.uniform(0, 1800))
    stream, watermark = BeamTestStream(), 0
    for i, (time, element) in enumerate(arriving):
        stream.add_elements([TimestampedValue(element, time)])
        oldest_to_come = min((t for t, _ in arriving[i + 1:]), default=watermark)
        if oldest_to_come > watermark and rng.random() < 0.7:
            watermark = oldest_to_come
            stream.advance_watermark_to(watermark)
    # Past the last deadline first: on a jump straight to the end, assert_that can miss the last rows.
    return stream.advance_watermark_to(COVERAGE[1] + 6 * 3600).advance_watermark_to_infinity()


@pytest.mark.parametrize("seed", range(6))
def test_streaming_labels_do_not_depend_on_arrival_order(seed):
    scores, tags = random_recording(seed)
    expected = [summary(row) for row in reference_labels(scores, tags, HOURS, COVERAGE)]
    events = [(to_epoch(e["meta"]["dt"]), record) for e in scores for record in tag_score(e)]
    events += [(to_epoch(e["meta"]["dt"]), record) for e in tags for record in tag_revert(e)]
    with BeamTestPipeline(options=PipelineOptions(streaming=True)) as p:
        rows = p | arrive_out_of_order(seed, events) | beam.ParDo(LabelEdits(HOURS, COVERAGE)).with_input_types(
            typing.Tuple[str, typing.Any])
        assert_that(rows | beam.Map(summary), equal_to(expected))


def label_stream(stream, hours=HOURS):
    """A test stream -> LabelEdits, past every deadline (see arrive_out_of_order)."""
    stream.advance_watermark_to(COVERAGE[1] + 6 * 3600).advance_watermark_to_infinity()
    return stream | beam.ParDo(LabelEdits(hours, COVERAGE)).with_input_types(typing.Tuple[str, typing.Any])


def at(clock, records):
    return [TimestampedValue(record, to_epoch(on_the_day(clock))) for record in records]


def new_revert(clock):
    return at(clock, tag_revert(tag("enwiki", 1, "10:00", clock, ["mw-reverted"], [])))


@pytest.mark.parametrize("first, second, expected, decided", [
    ("11:01", "10:59", ("enwiki:1", "reverted", 59.0), "10:59"),     # the first to arrive is after the deadline
    ("10:20", "10:01", ("enwiki:1", "reverted", 1.0), "10:01"),      # decided right after the revert, not at 11:00
    ("11:02", "11:01", ("enwiki:1", "not_reverted", None), "11:01"),
])
def test_the_earliest_revert_counts_even_if_it_arrives_last(first, second, expected, decided):
    stream = BeamTestStream().add_elements(at("10:00:02", tag_score(SCORES[0])))
    stream.add_elements(new_revert(first)).add_elements(new_revert(second))
    with BeamTestPipeline(options=PipelineOptions(streaming=True)) as p:
        rows = p | label_stream(stream)
        assert_that(rows | beam.Map(lambda row, t=beam.DoFn.TimestampParam: (*summary(row), to_iso(float(t))[11:16])),
                    equal_to([(*expected, decided)]))


def test_a_label_is_never_late():
    # The score comes hours after the revert. A label dated 10:01 would miss its hourly file, closed long ago.
    stream = BeamTestStream().add_elements(new_revert("10:01")).advance_watermark_to(to_epoch(on_the_day("12:29")))
    stream.add_elements(at("12:30", tag_score(score("enwiki", 1, "10:00", 0.8, "12:30"))))
    stream.advance_watermark_to(to_epoch(on_the_day("12:40")))       # the label is decided inside the hour of 12:30
    with BeamTestPipeline(options=PipelineOptions(streaming=True)) as p:
        hourly = (p | label_stream(stream, hours=3) | beam.WindowInto(FixedWindows(3600))
                  | beam.Map(lambda row: (row["key"], row["label"])) | beam.GroupByKey())
        assert_that(hourly | beam.MapTuple(lambda key, labels: (key, list(labels))), equal_to([("enwiki:1", ["reverted"])]))


# ------------------------------------------------------------- comparing outputs

def compare(tmp_path, monkeypatch, capsys, expected, actual):
    """compare_labels.py on two files -> (its last line, whether it succeeded)"""
    paths = []
    for name, rows in (("expected", expected), ("actual", actual)):
        paths.append(str(tmp_path / f"{name}.jsonl"))
        if rows is not None:
            with open(paths[-1], "w", encoding="utf-8") as f:
                f.writelines(json.dumps(dict(zip(("key", "label", "minutes_to_revert"), row))) + "\n" for row in rows)
    monkeypatch.setattr("sys.argv", ["compare_labels.py", *paths])
    error = None
    try:
        compare_labels.main()
    except SystemExit as stop:
        error = stop.code
    printed = capsys.readouterr().out.strip().splitlines()
    return printed[-1] if printed else error, error is None


def test_compare_labels(tmp_path, monkeypatch, capsys):
    a, b, not_a = ("enwiki:1", "reverted", 5.0), ("enwiki:2", "not_reverted", None), ("enwiki:1", "not_reverted", None)

    def outcome(expected, actual):
        return compare(tmp_path, monkeypatch, capsys, expected, actual)

    assert outcome([a, b], [b, a, a]) == ("MATCH", True)             # a repeated row is fine
    assert outcome([a, b], [a]) == ("DIFFERENT", False)
    assert outcome([a], [("enwiki:1", "reverted", 6.0)]) == ("DIFFERENT", False)
    assert outcome([a], [not_a, a]) == ("DIFFERENT", False)          # two rows for one edit that disagree
    for files in (([], []), (None, None), ([a], None)):              # empty or missing files
        message, succeeded = outcome(*files)
        assert message.startswith("nothing to compare") and not succeeded
