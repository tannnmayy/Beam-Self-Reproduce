"""A Beam source that reads Wikimedia EventStreams.

Step 2 of Beam-Self-Reproduce. It wraps the Step 1 stream reader in
Beam's UnboundedSource API (Python, experimental, Beam 2.76+), so Beam
decides when to read, saves our position in checkpoints, and tracks
event time with a watermark.

Two modes, same source:
  * live:   connect to stream.wikimedia.org (never ends)
  * replay: read a recording made by explore.py (ends at the last line)
"""

import json
import queue
import threading
import time

import requests
from apache_beam import coders
from apache_beam.io.unbounded_source import (
    CheckpointMark, UnboundedReader, UnboundedSource)
from apache_beam.utils.timestamp import MAX_TIMESTAMP, MIN_TIMESTAMP, Timestamp

from explore import BASE_URL, USER_AGENT, WIKI_FIELD, read_events


class StreamPosition(CheckpointMark):
    """Where we are in the stream: the SSE id of the last event we emitted."""

    def __init__(self, last_id):
        self.last_id = last_id

    def finalize_checkpoint(self):
        # Beam calls this once it has safely stored everything up to here.
        # A queue would be told "acknowledged" now; EventStreams is read-only,
        # so there is nothing to do.
        pass


class _LiveFeed:
    """Reads the live stream on a background thread into a queue.

    Beam's advance() must not wait for the network, so a thread does the
    waiting and advance() only looks into the queue.
    """

    def __init__(self, stream, wiki, last_id, since):
        self._url = BASE_URL + stream
        if since and not last_id:
            self._url += "?since=" + since
        self._wiki_field = WIKI_FIELD[stream]
        self._wiki = wiki
        self._last_id = last_id
        self.events = queue.Queue(maxsize=10_000)
        self._stopped = threading.Event()
        self._response = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stopped.is_set():
            headers = {"User-Agent": USER_AGENT}
            if self._last_id:
                headers["Last-Event-ID"] = self._last_id
            try:
                with requests.get(self._url, headers=headers, stream=True,
                                  timeout=(10, 60)) as response:
                    self._response = response
                    response.raise_for_status()
                    for event_id, data in read_events(response):
                        if self._stopped.is_set():
                            return
                        if event_id:
                            self._last_id = event_id
                        try:
                            event = json.loads(data)
                        except ValueError:
                            continue
                        if event.get(self._wiki_field) == self._wiki:
                            # Blocks while the queue is full: backpressure.
                            self.events.put((event_id, event))
            except (requests.RequestException, AttributeError):
                if not self._stopped.is_set():
                    time.sleep(2)

    def finished(self):
        return False  # a live stream never ends

    def stop(self):
        self._stopped.set()
        if self._response is not None:
            self._response.close()


class _ReplayFeed:
    """Reads a recording made by explore.py, resuming after `last_id`."""

    def __init__(self, path, wiki, wiki_field, last_id):
        self.events = queue.Queue()
        skipping = last_id is not None
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    saved = json.loads(line)
                except ValueError:
                    continue  # a half-written last line
                if skipping:
                    skipping = saved["id"] != last_id
                    continue
                if saved["event"].get(wiki_field) == wiki:
                    self.events.put((saved["id"], saved["event"]))

    def finished(self):
        return self.events.empty()

    def stop(self):
        pass


class EventStreamsReader(UnboundedReader):
    """Hands Beam one event at a time."""

    def __init__(self, source, last_id):
        self._source = source
        self._start_id = last_id
        self._feed = None
        self._current = None
        self._current_id = last_id
        self._current_time = None

    def start(self):
        s = self._source
        if s.replay_file:
            self._feed = _ReplayFeed(s.replay_file, s.wiki,
                                     WIKI_FIELD[s.stream], self._start_id)
        else:
            self._feed = _LiveFeed(s.stream, s.wiki, self._start_id, s.since)
        return self.advance()

    def advance(self):
        try:
            event_id, event = self._feed.events.get_nowait()
        except queue.Empty:
            return False  # nothing right now; Beam will ask again later
        self._current = event
        self._current_id = event_id
        self._current_time = Timestamp.from_rfc3339(event["meta"]["dt"])
        return True

    def get_current(self):
        return self._current

    def get_current_timestamp(self):
        return self._current_time

    def get_watermark(self):
        if self._feed is not None and self._feed.finished():
            return MAX_TIMESTAMP  # replay is over: no older events will come
        if self._current_time is None:
            return MIN_TIMESTAMP  # nothing seen yet
        # Step 1 showed events arrive in event-time order, so nothing older
        # than the last event should still come.
        return self._current_time

    def get_checkpoint_mark(self):
        return StreamPosition(self._current_id)

    def close(self):
        if self._feed is not None:
            self._feed.stop()


class EventStreamsSource(UnboundedSource):
    """One Wikimedia stream, filtered to one wiki."""

    def __init__(self, stream, wiki="enwiki", replay_file=None, since=None):
        self.stream = stream
        self.wiki = wiki
        self.replay_file = replay_file
        self.since = since

    def split(self, desired_num_splits, options=None):
        return [self]  # one HTTP connection; it cannot be split

    def create_reader(self, options, checkpoint_mark):
        last_id = checkpoint_mark.last_id if checkpoint_mark else None
        return EventStreamsReader(self, last_id)

    def get_checkpoint_mark_coder(self):
        return coders.PickleCoder()
