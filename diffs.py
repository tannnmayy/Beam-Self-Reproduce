"""Phase 5, step 2: fetch what an edit changed, politely, from Wikipedia.

    python diffs.py --sample out/judge/sample.jsonl     # fetch and cache them all

Wikipedia's compare endpoint returns the lines an edit touched. It answers
"429 too many requests" quickly, so we:
  * name the project in the User-Agent (Wikipedia asks for this);
  * send at most one request per second from this process;
  * wait and retry on 429 and server errors;
  * keep every answer in data/diffs/, so nothing is fetched twice.

A few edits can't be read any more: administrators hide the worst ones, and
Wikipedia then answers "403 forbidden". Those go to a separate output.
"""

import argparse
import json
import os
import threading
import time

import apache_beam as beam
import requests

from explore import USER_AGENT

API = "https://en.wikipedia.org/w/rest.php/v1/revision/{parent}/compare/{rev}"
CACHE = "data/diffs"
SECONDS_BETWEEN_REQUESTS = 1.0
CONTEXT_CHARS = 60          # text kept around a change inside a long line

# One request at a time for the whole process, however many threads Beam uses.
_turn = threading.Lock()
_next_allowed = 0.0


def _get(url, attempts=6):
    global _next_allowed
    for attempt in range(attempts):
        with _turn:
            wait = _next_allowed - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _next_allowed = time.monotonic() + SECONDS_BETWEEN_REQUESTS
            try:
                response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
            except requests.RequestException:
                response = None
        if response is not None and response.status_code == 200:
            return response.json()
        if response is not None and response.status_code not in (429, 500, 502, 503, 504):
            response.raise_for_status()             # e.g. 404: retrying won't help
        retry_after = response.headers.get("Retry-After", "") if response is not None else ""
        pause = float(retry_after) if retry_after.isdigit() else min(60, 2 ** (attempt + 1))
        time.sleep(pause)
    raise RuntimeError(f"no answer after {attempts} tries: {url}")


class Unreadable(Exception):
    """This edit's text is hidden or gone; retrying won't help."""


def compare(parent, rev, cache=CACHE):
    """The raw diff lines of one edit, from the cache or from Wikipedia."""
    path = os.path.join(cache, f"{parent}-{rev}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        if isinstance(saved, dict):                  # {"unreadable": "..."}: asked before
            raise Unreadable(saved["unreadable"])
        return saved
    try:
        lines = _get(API.format(parent=parent, rev=rev))["diff"]
    except requests.HTTPError as error:
        if error.response is None or error.response.status_code not in (403, 404):
            raise
        lines = {"unreadable": f"Wikipedia answered {error.response.status_code} (hidden or deleted)"}
    os.makedirs(cache, exist_ok=True)
    temporary = f"{path}.{threading.get_ident()}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(lines, f, ensure_ascii=False)
    os.replace(temporary, path)                      # never leave a half-written file
    if isinstance(lines, dict):
        raise Unreadable(lines["unreadable"])
    return lines


def _mark_changes(text, ranges):
    """'old [-removed-]{+added+} text', trimmed to a little context around each change.

    Wikipedia counts positions in UTF-8 bytes, not characters.
    """
    raw = text.encode("utf-8")
    parts, at = [], 0
    for i, r in enumerate(sorted(ranges, key=lambda r: r["start"])):
        start, end = r["start"], r["start"] + r["length"]
        before = raw[at:start].decode("utf-8", "replace")
        if i == 0 and len(before) > CONTEXT_CHARS:
            before = "…" + before[-CONTEXT_CHARS:]
        elif len(before) > 2 * CONTEXT_CHARS:
            before = before[:CONTEXT_CHARS] + "…" + before[-CONTEXT_CHARS:]
        change = raw[start:end].decode("utf-8", "replace")
        parts.append(before + (f"[-{change}-]" if r["type"] == 1 else f"{{+{change}+}}"))
        at = end
    after = raw[at:].decode("utf-8", "replace")
    parts.append(after[:CONTEXT_CHARS] + "…" if len(after) > CONTEXT_CHARS else after)
    return "".join(parts)


def format_diff(lines, limit=2000):
    """Diff lines -> text for the model, at most about `limit` characters.

    '+' an added line, '-' a removed line, '~' a changed line where
    [-...-] was removed and {+...+} was added, '>' a moved paragraph.
    """
    out = []
    for line in lines:
        kind, text = line["type"], line.get("text", "")
        ranges = line.get("highlightRanges") or []
        if kind == 0:
            continue                                 # unchanged context
        if kind == 1:
            out.append("+ " + text)
        elif kind == 2:
            out.append("- " + text)
        elif kind in (3, 5) and ranges:
            out.append(("~ " if kind == 3 else "> ") + _mark_changes(text, ranges))
        elif kind in (4, 5):
            out.append("> moved: " + text[:CONTEXT_CHARS] + ("…" if len(text) > CONTEXT_CHARS else ""))
    full = "\n".join(line for line in out if line.strip("+-~> \n"))
    if len(full) <= limit:
        return full
    return full[:limit] + f"\n[{len(full) - limit:,} more characters not shown]"


class FetchDiff(beam.DoFn):
    """Sample row -> the same row plus "diff" (text for the model).

    Edits that can't be read go to the tagged output "unreadable".
    """

    def __init__(self, cache=CACHE, limit=2000):
        self.cache = cache
        self.limit = limit

    def process(self, row):
        try:
            lines = compare(row["parent_id"], row["rev_id"], self.cache)
        except Unreadable as reason:
            yield beam.pvalue.TaggedOutput("unreadable", {"key": row["key"], "error": f"diff: {reason}"})
            return
        yield {**row, "diff": format_diff(lines, self.limit)}


def main():
    parser = argparse.ArgumentParser(description="Fetch and cache the diffs of a sample.")
    parser.add_argument("--sample", required=True)
    parser.add_argument("--cache", default=CACHE)
    args = parser.parse_args()
    with open(args.sample, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    failed = 0
    for i, row in enumerate(rows, 1):
        try:
            compare(row["parent_id"], row["rev_id"], args.cache)
        except (Unreadable, requests.RequestException, RuntimeError, KeyError) as error:
            failed += 1
            print(f"{row['key']}: {error!r}"[:200], flush=True)
        if i % 50 == 0 or i == len(rows):
            print(f"{i} of {len(rows)} diffs ready ({failed} failed)", flush=True)


if __name__ == "__main__":
    main()
