"""Tests for wiki_source.py. They use small made-up recordings, so no network."""

import json

import apache_beam as beam
from apache_beam.options.pipeline_options import PortableOptions
# Renamed so pytest does not mistake Beam's TestPipeline class for a test.
from apache_beam.testing.test_pipeline import TestPipeline as BeamTestPipeline
from apache_beam.testing.util import assert_that, equal_to
from apache_beam.utils.timestamp import MAX_TIMESTAMP, Timestamp

from beam_options import A_MONTH, pipeline_options
from wiki_source import EventStreamsSource, StreamPosition

STREAM = "mediawiki.page_revert_risk_prediction_change.v1"


def write_recording(path, wikis):
    """Write a fake explore.py recording: one event per wiki name, 1 s apart."""
    with open(path, "w", encoding="utf-8") as f:
        for i, wiki in enumerate(wikis):
            event = {"meta": {"dt": f"2026-12-18T10:00:0{i}Z"},
                     "wiki_id": wiki, "revision": {"rev_id": 100 + i}}
            f.write(json.dumps({"id": f"id-{i}", "event": event}) + "\n")


def read_all(reader):
    """Drain a reader the way Beam does: start once, then advance."""
    events = []
    has_data = reader.start()
    while has_data:
        events.append(reader.get_current())
        has_data = reader.advance()
    return events


def test_replay_reads_events_in_order_with_event_time(tmp_path):
    path = tmp_path / "rec.jsonl"
    write_recording(path, ["enwiki", "enwiki", "enwiki"])
    reader = EventStreamsSource(STREAM, replay_file=str(path)).create_reader(None, None)

    assert reader.start()
    assert reader.get_current()["revision"]["rev_id"] == 100
    assert reader.get_current_timestamp() == Timestamp.from_rfc3339("2026-12-18T10:00:00Z")
    assert reader.advance() and reader.advance()
    assert not reader.advance()
    assert reader.get_watermark() == MAX_TIMESTAMP  # replay finished


def test_other_wikis_are_skipped(tmp_path):
    path = tmp_path / "rec.jsonl"
    write_recording(path, ["enwiki", "frwiki", "enwiki"])
    reader = EventStreamsSource(STREAM, replay_file=str(path)).create_reader(None, None)
    assert [e["revision"]["rev_id"] for e in read_all(reader)] == [100, 102]


def test_resume_from_checkpoint_continues_after_last_event(tmp_path):
    path = tmp_path / "rec.jsonl"
    write_recording(path, ["enwiki"] * 5)
    source = EventStreamsSource(STREAM, replay_file=str(path))

    first = source.create_reader(None, None)
    first.start()
    first.advance()                       # emitted ids 0 and 1
    mark = first.get_checkpoint_mark()
    assert mark.last_id == "id-1"

    # Beam stores the mark with our coder, then builds a new reader from it.
    coder = source.get_checkpoint_mark_coder()
    restored = coder.decode(coder.encode(mark))
    second = source.create_reader(None, restored)
    assert [e["revision"]["rev_id"] for e in read_all(second)] == [102, 103, 104]


def test_pipeline_replay_end_to_end(tmp_path):
    path = tmp_path / "rec.jsonl"
    write_recording(path, ["enwiki", "dewiki", "enwiki", "enwiki"])
    with BeamTestPipeline() as p:
        rev_ids = (p
                   | beam.io.Read(EventStreamsSource(STREAM, replay_file=str(path)))
                   | beam.Map(lambda e: e["revision"]["rev_id"]))
        assert_that(rev_ids, equal_to([100, 102, 103]))


def test_position_keeps_the_id():
    assert StreamPosition("abc").last_id == "abc"


def test_a_live_run_is_not_cut_off_after_five_minutes():
    def timeout(*beam_args):
        return pipeline_options(beam_args).view_as(PortableOptions).job_server_timeout

    assert timeout("--streaming") == A_MONTH                      # Beam 2.78 would stop after 300 s
    assert timeout("--job_server_timeout=60") == 60               # your own value wins
