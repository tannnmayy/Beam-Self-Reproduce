"""Phase 5: a token meter that sits between Beam and a real model server.

    python token_proxy.py --upstream http://127.0.0.1:11434 --log out/judge/proxy.jsonl
    # then point any OpenAI-style client at http://127.0.0.1:8088/v1

It is not a fake server: every request goes on to the real one, unchanged.
For each request it writes one log line with the status, the time taken, the
token counts the server reported and, for a refused request, which limit it hit.
Answers the caller later throws away are logged too (for example when a whole
batch is retried). That is "level A",
the provider's truth, which Beam itself never shows.

Never logged: prompts, answers, error messages (they can name your account) and
the headers that carry your API key.

One difference from a direct connection: if the caller gives up (a timeout),
the meter still waits for the server's answer, so it can count the tokens.
Without the meter, a server may notice and stop early.

Extras for experiments and tests:
  --fail-rate 0.03 --seed 7   answer that share of requests with a 429 (logged as "injected")
  --fail-nth 2,5              fail exactly these requests (1 = the first)
  --record file.jsonl         also save each real answer (use made-up prompts only)
  --replay file.jsonl         answer from such a file; no server or key needed
  --max-temp 80               before each request, wait until the GPU is cooler than this
                              (a hot laptop GPU runs about 5 times slower); one request at a time
"""

import argparse
import contextlib
import hashlib
import json
import random
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

NOT_FORWARDED = {"host", "content-length", "connection", "accept-encoding", "x-experiment"}
# Headers about this connection, not about the answer. Everything else goes back to
# the caller, above all "Retry-After": it says how long to wait after a 429.
NOT_RETURNED = {"connection", "keep-alive", "transfer-encoding", "content-encoding", "content-length", "date", "server"}
JSON = {"Content-Type": "application/json"}


def request_key(body):
    """The same request always gets the same key, whatever the field order."""
    return hashlib.sha256(json.dumps(json.loads(body), sort_keys=True).encode()).hexdigest()


def read_usage(answer):
    """Token counts in one shape, for OpenAI-style and Gemini answers."""
    usage = answer.get("usage") if isinstance(answer, dict) else None
    if usage and "total_input_tokens" in usage:                  # Gemini's Decisions API
        return {"prompt": usage["total_input_tokens"], "completion": usage.get("total_output_tokens", 0),
                "total": usage.get("total_tokens"), "reasoning": usage.get("total_thought_tokens")}
    if usage:
        details = usage.get("completion_tokens_details") or {}
        return {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens"),
                "total": usage.get("total_tokens"), "reasoning": details.get("reasoning_tokens")}
    meta = answer.get("usageMetadata") if isinstance(answer, dict) else None
    if meta:
        return {"prompt": meta.get("promptTokenCount"), "completion": meta.get("candidatesTokenCount"),
                "total": meta.get("totalTokenCount"), "reasoning": meta.get("thoughtsTokenCount")}
    return None


def read_limit(content, headers):
    """Why a request was refused: the limits it hit, and the seconds the server asks us to wait."""
    text = content.decode("utf-8", "replace")
    hit = re.findall(r"\bon ([a-z ]+ \([A-Z]+\)): Limit (\d+)", text)                      # Groq, OpenAI
    hit += zip(re.findall(r'"quotaId":\s*"([^"]+)"', text), re.findall(r'"quotaValue":\s*"(\d+)"', text))   # Gemini
    delay = re.findall(r'"retryDelay":\s*"([\d.]+)', text)
    asked = [v for k, v in headers.items() if k.lower() == "retry-after"]
    seconds = [float(v) for v in asked + delay if re.fullmatch(r"[\d.]+", v)]           # it may also be a date: skip that
    return {"hit": [f"{name}: {value}" for name, value in hit], "wait_seconds": seconds[0] if seconds else None}


def gpu_temperature():
    """Degrees Celsius, or None when there is no NVIDIA GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class TokenMeter(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, upstream=None, log=None, fail_rate=0.0, seed=0,
                 fail_nth=(), record=None, replay=None, max_temp=None):
        super().__init__(address, _Handler)
        self.max_temp, self.cooling = max_temp, threading.Lock()
        self.upstream = (upstream or "").rstrip("/")
        self.log, self.record = log, record
        self.fail_rate, self.fail_nth = fail_rate, set(fail_nth)
        self.random, self.count, self.lock = random.Random(seed), 0, threading.Lock()
        self.replay = None
        if replay:
            with open(replay, encoding="utf-8") as f:
                self.replay = {r["key"]: r for r in map(json.loads, f)}

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):       # a caller that hangs up is nothing special
            super().handle_error(request, client_address)

    def next_request_fails(self):
        with self.lock:
            self.count += 1
            return self.count in self.fail_nth or self.random.random() < self.fail_rate

    def forward(self, **request):
        """Send one request upstream. -> (response, milliseconds, milliseconds waited to cool)"""
        waited = 0.0
        with self.cooling if self.max_temp else contextlib.nullcontext():
            if self.max_temp:
                started = time.monotonic()
                if (gpu_temperature() or 0) > self.max_temp:
                    while (gpu_temperature() or 0) > self.max_temp - 8:     # cool well below the limit
                        time.sleep(2)
                waited = time.monotonic() - started
            started = time.monotonic()
            response = requests.request(timeout=(10, 600), **request)
            return response, round((time.monotonic() - started) * 1000), round(waited * 1000)

    def write(self, path, row):
        if path:
            with self.lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.answer()

    def do_POST(self):
        self.answer()

    def answer(self):
        meter = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        source, status, content, headers, ms, waited_ms = self.produce(body)
        row = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "experiment": self.headers.get("X-Experiment", ""), "path": self.path.split("?")[0],
               "source": source, "status": status, "ms": ms, "waited_ms": waited_ms,
               "usage": None, "refused": None, "client_gone": False,
               # e.g. {"remaining-requests": "93"}: how much of the provider's limits is left
               "left": {k.lower()[12:]: v for k, v in headers.items() if k.lower().startswith("x-ratelimit-")}}
        if status in (429, 503) and source == "upstream":
            row["refused"] = read_limit(content, headers)
        try:
            row["model"] = json.loads(body).get("model") if body else None
            answer = json.loads(content)
            row["usage"] = read_usage(answer) if status == 200 else None
        except (ValueError, AttributeError):
            pass
        try:
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except ConnectionError:
            row["client_gone"] = True               # the caller gave up; the server still worked
        meter.write(meter.log, row)                 # after the answer: only now do we know if the caller was there

    def produce(self, body):
        """-> (source, status, body bytes, headers, upstream ms, ms waited to cool)"""
        meter = self.server
        if body and (json.loads(body) or {}).get("stream"):
            return "meter", 400, b'{"error": {"message": "the meter does not support streaming"}}', JSON, 0, 0
        if meter.next_request_fails():
            return ("injected", 429,
                    b'{"error": {"message": "injected by token_proxy", "type": "rate_limit_error", "code": 429}}',
                    JSON, 0, 0)
        if meter.replay is not None:
            saved = meter.replay.get(request_key(body))
            if saved is None:
                return "replay", 404, b'{"error": {"message": "this request is not in the recording"}}', JSON, 0, 0
            return "replay", saved["status"], saved["answer"].encode("utf-8"), JSON, 0, 0
        headers = {k: v for k, v in self.headers.items() if k.lower() not in NOT_FORWARDED}
        try:
            r, ms, waited_ms = meter.forward(method=self.command, url=meter.upstream + self.path,
                                             data=body, headers=headers)
        except requests.RequestException as error:
            return ("upstream", 502, json.dumps({"error": {"message": f"upstream: {type(error).__name__}"}}).encode(),
                    JSON, 0, 0)
        if meter.record and r.status_code == 200 and body:
            meter.write(meter.record, {"key": request_key(body), "path": self.path, "status": 200, "answer": r.text})
        kept = {k: v for k, v in r.headers.items() if k.lower() not in NOT_RETURNED}
        return "upstream", r.status_code, r.content, kept, ms, waited_ms

    def log_message(self, format, *args):
        pass                                        # our own log has everything we need


def start(**kwargs):
    """Start a meter in the background (for tests); returns it. Stop with .shutdown()."""
    meter = TokenMeter(("127.0.0.1", kwargs.pop("port", 0)), **kwargs)
    threading.Thread(target=meter.serve_forever, daemon=True).start()
    return meter


def main():
    parser = argparse.ArgumentParser(description="A token meter in front of a real model server.")
    parser.add_argument("--upstream", help="e.g. http://127.0.0.1:11434 (Ollama) or "
                                           "https://generativelanguage.googleapis.com (Gemini)")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--log", required=True)
    parser.add_argument("--fail-rate", type=float, default=0.0)
    parser.add_argument("--fail-nth", default="", help="comma-separated request numbers")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record")
    parser.add_argument("--replay")
    parser.add_argument("--max-temp", type=int, help="wait before each request until the GPU is cooler than this")
    args = parser.parse_args()
    if not (args.upstream or args.replay):
        parser.error("give --upstream (a real server) or --replay (a recording)")
    meter = TokenMeter(("127.0.0.1", args.port), upstream=args.upstream, log=args.log,
                       fail_rate=args.fail_rate, seed=args.seed, record=args.record, replay=args.replay,
                       fail_nth=[int(n) for n in args.fail_nth.split(",") if n], max_temp=args.max_temp)
    print(f"token meter: {meter.url} -> {args.upstream or 'recording ' + args.replay}, log {args.log}", flush=True)
    try:
        meter.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
