"""Phase 3, steps 2 and 3: the same labels with Beam.

Bounded (reads the two recordings as files, groups with CoGroupByKey):
    python label_pipelines.py bounded --scores data/raw/scores_night.jsonl \
        --tags data/raw/tags_night.jsonl --hours 6 --out out/labels_bounded.jsonl

Streaming (state + event-time timers; replay the recordings, or go live):
    python label_pipelines.py stream --scores data/raw/scores_night.jsonl \
        --tags data/raw/tags_night.jsonl --hours 6 --out out/labels_stream
    python label_pipelines.py stream --hours 6 --out out/labels_live      # live
"""

import argparse
import json
import logging
import typing

import apache_beam as beam
from apache_beam.coders import BooleanCoder, PickleCoder
from apache_beam.io import fileio
from apache_beam.metrics import Metrics
from apache_beam.options.pipeline_options import PipelineOptions
from apache_beam.transforms import window
from apache_beam.transforms.timeutil import TimeDomain
from apache_beam.transforms.userstate import (ReadModifyWriteStateSpec,
                                              TimerSpec, on_timer)
from apache_beam.utils.timestamp import Timestamp

from labels import (coverage_of, label_edit, parse_line, revert_record,
                    score_record, to_iso)
from wiki_source import EventStreamsSource

SCORES = "mediawiki.page_revert_risk_prediction_change.v1"
TAGS = "mediawiki.revision-tags-change"


# ---------------------------------------------------------------- step 2

def label_group(element, hours, coverage):
    """CoGroupByKey output for one edit -> its label (or nothing, if never scored)."""
    key, grouped = element
    if not grouped["score"]:
        return []                       # a revert of an edit we never saw scored
    score = grouped["score"][0]         # first score (there should be only one)
    reverts = [r["reverted_at"] for r in grouped["revert"]]
    return [label_edit(score, min(reverts) if reverts else None, hours, coverage)]


def build_bounded(p, score_path, tag_path, hours, coverage):
    scores = (p
              | "Read scores" >> beam.io.ReadFromText(score_path)
              | "Parse scores" >> beam.FlatMap(lambda line: [e] if (e := parse_line(line)) else [])
              | "Score records" >> beam.Map(score_record)
              | "Key scores" >> beam.Map(lambda r: (r["key"], r)))
    reverts = (p
               | "Read tags" >> beam.io.ReadFromText(tag_path)
               | "Parse tags" >> beam.FlatMap(lambda line: [e] if (e := parse_line(line)) else [])
               | "New reverts only" >> beam.FlatMap(lambda e: [r] if (r := revert_record(e)) else [])
               | "Key reverts" >> beam.Map(lambda r: (r["key"], r)))
    return ({"score": scores, "revert": reverts}
            | "Join by edit" >> beam.CoGroupByKey()
            | "Label" >> beam.FlatMap(label_group, hours, coverage))


# ---------------------------------------------------------------- step 3

def tag_score(event):
    record = score_record(event)
    yield record["key"], ("score", record)


def tag_revert(event):
    record = revert_record(event)
    if record is not None:
        yield record["key"], ("revert", record)


class LabelEdits(beam.DoFn):
    """Per edit: remember the score and/or revert, decide at the deadline.

    State (one small box per edit key, kept by the runner):
      score   the score record, once seen
      revert  the first new-revert record, once seen
      done    True once a label was emitted (later duplicates are ignored)
    Timer:
      deadline  fires when the watermark passes edit time + N hours
    """
    SCORE = ReadModifyWriteStateSpec("score", PickleCoder())
    REVERT = ReadModifyWriteStateSpec("revert", PickleCoder())
    DONE = ReadModifyWriteStateSpec("done", BooleanCoder())
    DEADLINE = TimerSpec("deadline", TimeDomain.WATERMARK)

    def __init__(self, hours, coverage=(None, None)):
        self.hours = hours
        self.coverage = coverage
        self.reverted = Metrics.counter("labels", "reverted")
        self.not_reverted = Metrics.counter("labels", "not_reverted")
        self.unknown = Metrics.counter("labels", "unknown")
        self.orphans = Metrics.counter("labels", "orphan_reverts")
        self.duplicates = Metrics.counter("labels", "duplicates_ignored")

    def process(self, element,
                score=beam.DoFn.StateParam(SCORE),
                revert=beam.DoFn.StateParam(REVERT),
                done=beam.DoFn.StateParam(DONE),
                deadline=beam.DoFn.TimerParam(DEADLINE)):
        key, (kind, record) = element
        if done.read():
            self.duplicates.inc()
            return
        box = score if kind == "score" else revert
        if box.read() is not None:
            self.duplicates.inc()       # same edit seen twice (e.g. a replayed row)
            return
        box.write(record)
        # Both record kinds carry the edit time, so either can set the deadline.
        # 1 ms later, because a watermark AT the deadline still allows events from exactly then.
        deadline.set(Timestamp(record["edit_time"] + self.hours * 3600 + 0.001))

        s, r = score.read(), revert.read()
        if s is not None and r is not None:
            row = label_edit(s, r["reverted_at"], self.hours, self.coverage)
            if row["label"] == "reverted":
                self.reverted.inc()
                done.write(True)        # keep state until the timer, to ignore repeats
                yield row

    @on_timer(DEADLINE)
    def at_deadline(self,
                    score=beam.DoFn.StateParam(SCORE),
                    revert=beam.DoFn.StateParam(REVERT),
                    done=beam.DoFn.StateParam(DONE)):
        s, r = score.read(), revert.read()
        if s is not None and not done.read():
            row = label_edit(s, r["reverted_at"] if r else None, self.hours, self.coverage)
            (self.unknown if row["label"] == "unknown" else self.not_reverted).inc()
            yield row
        elif s is None and r is not None:
            self.orphans.inc()          # a revert for an edit never scored
        score.clear()
        revert.clear()
        done.clear()


def build_streaming(p, hours, coverage, score_path=None, tag_path=None, since=None):
    scores = (p
              | "Read scores" >> beam.io.Read(EventStreamsSource(SCORES, replay_file=score_path, since=since))
              | "Key scores" >> beam.FlatMap(tag_score))
    reverts = (p
               | "Read tags" >> beam.io.Read(EventStreamsSource(TAGS, replay_file=tag_path, since=since))
               | "Key new reverts" >> beam.FlatMap(tag_revert))
    return ((scores, reverts)
            | "Merge streams" >> beam.Flatten()
            | "Label" >> beam.ParDo(LabelEdits(hours, coverage)).with_input_types(
                typing.Tuple[str, typing.Any]))


# ---------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description="Phase 3 labels with Beam.")
    parser.add_argument("mode", choices=["bounded", "stream"])
    parser.add_argument("--scores", help="scores recording (required for bounded; replay for stream)")
    parser.add_argument("--tags", help="tags recording (required for bounded; replay for stream)")
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--since", help="live stream mode: start at this UTC time")
    parser.add_argument("--out", required=True,
                        help="bounded: one .jsonl file; stream: a folder of hourly files")
    args, beam_args = parser.parse_known_args()

    coverage = (None, None)
    if args.scores and args.tags:
        coverage = coverage_of(args.scores, args.tags)
        print("coverage:", to_iso(coverage[0]), "to", to_iso(coverage[1]))
    elif args.mode == "bounded":
        parser.error("bounded mode needs --scores and --tags")

    with beam.Pipeline(options=PipelineOptions(beam_args)) as p:
        if args.mode == "bounded":
            labels = build_bounded(p, args.scores, args.tags, args.hours, coverage)
            (labels
             | "To JSON" >> beam.Map(json.dumps)
             | "Write" >> beam.io.WriteToText(args.out, shard_name_template=""))
        else:
            labels = build_streaming(p, args.hours, coverage, args.scores, args.tags, args.since)
            (labels
             | "To JSON" >> beam.Map(json.dumps)
             | "Hourly windows" >> beam.WindowInto(window.FixedWindows(3600))
             | "Write hourly files" >> fileio.WriteToFiles(
                 path=args.out, file_naming=fileio.default_file_naming("labels", ".jsonl")))


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped by you (Ctrl+C)")
