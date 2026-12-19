"""Phase 3 rules: what "reverted within N hours" means, in one place.

All three implementations (plain Python, bounded Beam, streaming Beam) use
these definitions, so their results can be compared edit by edit.

Definitions
  * edit key:    "<wiki>:<revision id>", e.g. "enwiki:1392256110"
  * edit time:   when the edit was made (revision.rev_dt in the scores
                 stream, rev_timestamp in the tags stream; they are equal)
  * new revert:  a tag change where "mw-reverted" is in tags but was not
                 in prior_state.tags
  * deadline:    edit time + N hours
  * unknown:     the recording does not fully cover [edit time, deadline].
                 This wins even if a revert was seen: keeping the reverted
                 edits but not their unreverted neighbours would over-count
                 reverts (censoring bias)
  * reverted:    otherwise, a new revert arrived at or before the deadline
                 (inclusive)
  * not_reverted: otherwise
"""

import json
from datetime import datetime, timezone

REVERTED = "mw-reverted"


def to_epoch(text):
    """'2026-12-18T17:23:31.045Z' -> seconds since 1970 (a float)."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def to_iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def parse_line(line):
    """One line of an explore.py recording -> the event dict, or None if broken."""
    try:
        return json.loads(line)["event"]
    except (ValueError, KeyError):
        return None


def score_record(event):
    """A scores-stream event -> the few fields Phase 3 needs."""
    wiki, rev_id = event["wiki_id"], event["revision"]["rev_id"]
    return {
        "key": f"{wiki}:{rev_id}",
        "wiki": wiki,
        "rev_id": rev_id,
        "edit_time": to_epoch(event["revision"]["rev_dt"]),
        "risk": event["predicted_classification"]["probabilities"]["true"],
    }


def is_new_revert(event):
    """True only for the tag change that ADDS mw-reverted."""
    before = event.get("prior_state", {}).get("tags", [])
    return REVERTED in event.get("tags", []) and REVERTED not in before


def revert_record(event):
    """A tags-stream event -> a revert record, or None if it is not a new revert."""
    if not is_new_revert(event):
        return None
    wiki, rev_id = event["database"], event["rev_id"]
    return {
        "key": f"{wiki}:{rev_id}",
        "edit_time": to_epoch(event["rev_timestamp"]),
        "reverted_at": to_epoch(event["meta"]["dt"]),
    }


def label_edit(score, first_revert_at, hours, coverage=(None, None)):
    """Decide the label for one scored edit.

    first_revert_at: time of the earliest new revert for this edit, or None.
    coverage: (start, end) epoch seconds the recording covers; None = open.
    """
    deadline = score["edit_time"] + hours * 3600
    start, end = coverage
    covered = not ((start is not None and score["edit_time"] < start) or
                   (end is not None and deadline > end))
    if not covered:
        label = "unknown"           # checked first: see "unknown" in the module notes
    elif first_revert_at is not None and first_revert_at <= deadline:
        label = "reverted"
    else:
        label = "not_reverted"
    minutes = None
    if label == "reverted":
        minutes = round((first_revert_at - score["edit_time"]) / 60, 2)
    return {
        "key": score["key"],
        "wiki": score["wiki"],
        "rev_id": score["rev_id"],
        "edit_time": to_iso(score["edit_time"]),
        "risk": score["risk"],
        "label": label,
        "minutes_to_revert": minutes,
    }


def coverage_of(score_path, tag_path):
    """(start, end) of the time BOTH recordings cover, using meta.dt."""
    spans = []
    for path in (score_path, tag_path):
        first = last = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                event = parse_line(line)
                if event is None:
                    continue
                t = to_epoch(event["meta"]["dt"])
                first = t if first is None else min(first, t)
                last = t if last is None else max(last, t)
        spans.append((first, last))
    return max(s[0] for s in spans), min(s[1] for s in spans)
