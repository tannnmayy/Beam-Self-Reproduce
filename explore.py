"""Record one Wikimedia EventStreams stream to a JSON Lines file.

Step 1 of Beam-Self-Reproduce (no Beam yet). It reads server-sent events,
keeps the events for one wiki, and writes one JSON object per line:

    {"id": "<SSE id>", "received": "<UTC time we got it>", "event": {...}}

Wikimedia closes every connection after 15 minutes, so the script
reconnects and resumes from the last id it saw (the Last-Event-ID header).
If the output file already exists, it resumes after the last saved event.
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone

import requests

BASE_URL = "https://stream.wikimedia.org/v2/stream/"
USER_AGENT = (
    "Beam-Self-Reproduce/0.1 "
    "(https://github.com/tannnmayy/Beam-Self-Reproduce)"
)

# The two streams store the wiki's name in different fields.
WIKI_FIELD = {
    "mediawiki.page_revert_risk_prediction_change.v1": "wiki_id",
    "mediawiki.revision-tags-change": "database",
}


def read_events(response):
    """Yield (event_id, data) for each event in an SSE response."""
    event_id, data_lines = None, []
    for raw in response.iter_lines():
        line = raw.decode("utf-8")
        if line == "":
            # A blank line ends an event.
            if data_lines:
                yield event_id, "\n".join(data_lines)
            event_id, data_lines = None, []
        elif line.startswith(":"):
            # A comment line, such as the ":ok" the server sends first.
            continue
        else:
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "id":
                event_id = value
            elif field == "data":
                data_lines.append(value)
            # Other fields ("event", "retry") are not needed.


def last_saved_id(path):
    """Return the id of the last event saved in `path`, or None."""
    if not os.path.exists(path):
        return None
    last = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last = json.loads(line)["id"]
    return last


def record(stream, wiki, minutes, out_path):
    wiki_field = WIKI_FIELD[stream]
    last_id = last_saved_id(out_path)
    if last_id:
        print("resuming after", last_id)

    stop_at = time.monotonic() + minutes * 60
    seen = kept = bad = connections = 0

    with open(out_path, "a", encoding="utf-8") as out:
        while time.monotonic() < stop_at:
            headers = {"User-Agent": USER_AGENT}
            if last_id:
                headers["Last-Event-ID"] = last_id
            connections += 1
            try:
                with requests.get(BASE_URL + stream, headers=headers,
                                  stream=True, timeout=(10, 60)) as response:
                    response.raise_for_status()
                    for event_id, data in read_events(response):
                        seen += 1
                        if event_id:
                            last_id = event_id
                        try:
                            event = json.loads(data)
                        except ValueError:
                            bad += 1
                            continue
                        if event.get(wiki_field) == wiki:
                            saved = {
                                "id": event_id,
                                "received": datetime.now(timezone.utc).isoformat(),
                                "event": event,
                            }
                            out.write(json.dumps(saved, ensure_ascii=False) + "\n")
                            kept += 1
                            if kept % 100 == 0:
                                out.flush()
                                print(f"kept {kept} of {seen} events "
                                      f"(connection {connections})")
                        if time.monotonic() >= stop_at:
                            break
                print(f"connection {connections} closed")
            except requests.RequestException as error:
                print(f"connection {connections} failed: {error!r}")
                time.sleep(2)

    print(f"done: kept {kept} of {seen} events, {bad} unreadable, "
          f"{connections} connection(s)")
    print("last id:", last_id)


def main():
    parser = argparse.ArgumentParser(
        description="Record a Wikimedia stream to a JSON Lines file.")
    parser.add_argument("--stream", required=True, choices=sorted(WIKI_FIELD))
    parser.add_argument("--wiki", default="enwiki")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    folder = os.path.dirname(args.out)
    if folder:
        os.makedirs(folder, exist_ok=True)
    try:
        record(args.stream, args.wiki, args.minutes, args.out)
    except KeyboardInterrupt:
        print("\nstopped by you (Ctrl+C); everything received so far is saved")


if __name__ == "__main__":
    main()