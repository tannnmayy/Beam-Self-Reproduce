"""Make the public synthetic recording in examples/ (no real Wikipedia data).

    python make_fixture.py

It writes two files in the same format as explore.py recordings, so the whole
pipeline can run on them without network access or private data:
  examples/scores_sample.jsonl   480 made-up scored edits, 10:00-14:00 UTC
  examples/tags_sample.jsonl     made-up tag changes: reverts (some late),
                                 repeat tags, unrelated tags, orphan reverts
The same seed always gives the same files.
"""

import json
import os
import random
from datetime import datetime, timedelta, timezone

START = datetime(2026, 12, 18, 10, 0, 0, tzinfo=timezone.utc)
EDITS = 480                 # one edit every 30 seconds for 4 hours
SEED = 2027


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    rng = random.Random(SEED)
    scores, tags = [], []
    for i in range(EDITS):
        rev = 100_000 + i
        edit_time = START + timedelta(seconds=30 * i)
        risk = round(rng.betavariate(0.8, 1.6), 4)            # mostly low, a few very high
        scores.append((edit_time + timedelta(seconds=rng.uniform(1, 20)), {
            "meta": {}, "wiki_id": "enwiki",
            "revision": {"rev_id": rev, "rev_dt": iso(edit_time)},
            "predicted_classification": {"probabilities": {"true": risk}}}))

        if rng.random() < 0.3:                                 # an unrelated tag
            tags.append((edit_time + timedelta(minutes=rng.uniform(0, 30)),
                         tag_event(rev, edit_time, ["mobile edit"], [])))
        if rng.random() < 0.02 + 0.5 * risk ** 2:              # riskier edits get reverted more
            delay = timedelta(minutes=rng.expovariate(1 / 25))  # mostly minutes, some > 1 hour
            tags.append((edit_time + delay, tag_event(rev, edit_time, ["mw-reverted"], [])))
            if rng.random() < 0.2:                             # a later, non-new revert tag
                tags.append((edit_time + delay + timedelta(minutes=2),
                             tag_event(rev, edit_time, ["mw-reverted", "mw-rollback"], ["mw-reverted"])))

    for i in range(10):                                        # orphan reverts of old edits
        old = START - timedelta(days=3, minutes=i)
        tags.append((START + timedelta(minutes=5 + 20 * i), tag_event(50_000 + i, old, ["mw-reverted"], [])))

    os.makedirs("examples", exist_ok=True)
    write("examples/scores_sample.jsonl", scores)
    write("examples/tags_sample.jsonl", tags)
    print(f"wrote {len(scores)} scores and {len(tags)} tag changes to examples/")


def tag_event(rev, edit_time, tags, prior):
    return {"meta": {}, "database": "enwiki", "rev_id": rev, "rev_timestamp": iso(edit_time),
            "tags": tags, "prior_state": {"tags": prior}}


def write(path, timed_events):
    timed_events.sort(key=lambda pair: pair[0])                # like a real stream: by time
    end = START + timedelta(hours=4)
    with open(path, "w", encoding="utf-8") as f:
        n = 0
        for t, event in timed_events:
            if t > end:
                continue                                       # the recording stops at 14:00
            event["meta"] = {"dt": iso(t), "id": f"{os.path.basename(path)}-{n}"}
            f.write(json.dumps({"id": f"fixture-{n}", "event": event}) + "\n")
            n += 1


if __name__ == "__main__":
    main()
