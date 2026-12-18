"""Step 2 pipeline: read one Wikimedia stream with Beam and print each edit.

Live (runs until Ctrl+C):
    python run_pipeline.py --stream mediawiki.page_revert_risk_prediction_change.v1

Replay a recording (ends by itself):
    python run_pipeline.py --stream mediawiki.page_revert_risk_prediction_change.v1 \
        --replay data/raw/scores_night.jsonl
"""

import argparse
import logging

import apache_beam as beam
from apache_beam.options.pipeline_options import PipelineOptions

from explore import WIKI_FIELD
from wiki_source import EventStreamsSource


def summarize(event):
    """Keep the few fields we care about, as one readable line."""
    meta = event["meta"]
    if "predicted_classification" in event:
        risk = event["predicted_classification"]["probabilities"]["true"]
        return (f"{meta['dt']}  {event['wiki_id']}  rev {event['revision']['rev_id']}"
                f"  risk {risk:.2f}")
    return f"{meta['dt']}  {event['database']}  rev {event['rev_id']}  tags {event['tags']}"


def main():
    parser = argparse.ArgumentParser(description="Read a Wikimedia stream with Beam.")
    parser.add_argument("--stream", required=True, choices=sorted(WIKI_FIELD))
    parser.add_argument("--wiki", default="enwiki")
    parser.add_argument("--replay", help="a recording made by explore.py")
    parser.add_argument("--since", help="live mode: start at this UTC time, e.g. 2026-12-19T10:00:00Z")
    args, beam_args = parser.parse_known_args()

    source = EventStreamsSource(args.stream, args.wiki,
                                replay_file=args.replay, since=args.since)
    options = PipelineOptions(beam_args)
    with beam.Pipeline(options=options) as p:
        (p
         | "Read stream" >> beam.io.Read(source)
         | "Summarize" >> beam.Map(summarize)
         | "Print" >> beam.Map(print))


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped by you (Ctrl+C)")
