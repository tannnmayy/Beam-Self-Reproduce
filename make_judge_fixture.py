"""Make the public Phase 5 test data: made-up edits, and REAL model answers to them.

    python make_judge_fixture.py                       # the made-up edits only
    python make_judge_fixture.py --record qwen3:4b     # also record real answers (needs Ollama)
    python make_judge_fixture.py --record gemini-decision-2     # the same with Google (needs GEMINI_API_KEY)
    python make_judge_fixture.py --record-agent gemini-3.5-flash-lite     # the agent's model calls (needs google-adk too)

Try the judge offline, without a model, a key or the network (two terminals):
    python token_proxy.py --replay examples/judge_recording.jsonl --log out/demo/meter.jsonl
    python make_judge_fixture.py --cache out/demo/diffs
    python judge.py --sample examples/judge_sample.jsonl --cache out/demo/diffs --model qwen3:4b \
        --base-url http://127.0.0.1:8088/v1 --experiment demo --out out/demo/judged
    python token_report.py --meter out/demo/meter.jsonl --runs out/demo/judged

Writes examples/judge_sample.jsonl (8 invented edits), examples/judge_diffs.json
(their diffs, in Wikipedia's format) and, with --record, the model's real answers, which
the tests replay without any server or key: examples/judge_recording.jsonl (Ollama),
examples/decision_recording.jsonl (Google) or examples/agent_recording.jsonl (the agent).
No real Wikipedia text: real vandalism doesn't belong in a public repository.
"""

import argparse
import json
import os

# (title, diff line type, text, highlight ranges, made-up risk, made-up label)
EDITS = [
    ("Willow River", 3, "The river flwsflows north into the lake.",
     [{"start": 10, "length": 4, "type": 1}, {"start": 14, "length": 5, "type": 0}], 0.05, "not_reverted"),
    ("Willow River", 1, "asdfasdf hello this is a test", None, 0.62, "reverted"),
    ("Granite Hall", 1, "my cat is the mayor lol", None, 0.95, "reverted"),
    ("Old Mill Bridge", 1, "The bridge was repainted in 2019.<ref>City Report 2019, p. 4</ref>", None, 0.12, "not_reverted"),
    ("Exampleville", 3, "The town has a population of 12,40099,999.",
     [{"start": 29, "length": 6, "type": 1}, {"start": 35, "length": 6, "type": 0}], 0.71, "reverted"),
    ("Harbour School", 2, "The school was founded in 1921 by a group of local teachers.", None, 0.44, "not_reverted"),
    ("Willow River", 1, "[[Category:Rivers of Exampleland]]", None, 0.08, "not_reverted"),
    ("Exampleville", 1, "Visit besthotels.example for the CHEAPEST rooms in town!!!", None, 0.83, "reverted"),
]
# How to reach each kind of model: server, path of its API, judge engine, key, recording
OLLAMA = ("http://127.0.0.1:11434", "/v1", "decision", None, "examples/judge_recording.jsonl")
GOOGLE = ("https://generativelanguage.googleapis.com", "/v1beta", "gemini-decision", "GEMINI_API_KEY",
          "examples/decision_recording.jsonl")
AGENT_RECORDING = "examples/agent_recording.jsonl"


def rows():
    for i, (title, _, _, _, risk, label) in enumerate(EDITS):
        band = next(f"{lo}-{hi}" for lo, hi in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0)) if risk <= hi)
        yield {"key": f"enwiki:{900000 + i}", "wiki": "enwiki", "rev_id": 900000 + i, "parent_id": 800000 + i,
               "title": title, "edit_time": f"2026-12-18T{19 if i % 2 else 22}:00:00Z", "risk": risk, "label": label,
               "minutes_to_revert": 5.0 if label == "reverted" else None,
               "period": "early" if i % 2 else "late", "band": band, "weight": 1.0}


def diffs():
    return {f"{800000 + i}-{900000 + i}": [{"type": kind, "lineNumber": 1, "text": text,
                                            **({"highlightRanges": ranges} if ranges else {})}]
            for i, (_, kind, text, ranges, _, _) in enumerate(EDITS)}


def write_cache(folder):
    """One file per edit, as diffs.compare() would have saved it."""
    os.makedirs(folder, exist_ok=True)
    for name, lines in diffs().items():
        with open(os.path.join(folder, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(lines, f)


def record_agent(model):
    import tempfile
    from types import SimpleNamespace

    import agent_judge
    import token_proxy
    if os.path.exists(AGENT_RECORDING):
        os.remove(AGENT_RECORDING)
    with tempfile.TemporaryDirectory() as folder:
        write_cache(folder)
        meter = token_proxy.start(upstream=GOOGLE[0], log=os.path.join(folder, "log.jsonl"), record=AGENT_RECORDING)
        agent_judge.run(SimpleNamespace(
            sample="examples/judge_sample.jsonl", model=model, base_url=meter.url, limit=8, skip=0, batch=1, attempts=6,
            cache=folder, experiment="record", out=os.path.join(folder, "judged")))
        meter.shutdown()
    with open(AGENT_RECORDING, encoding="utf-8") as f:
        print(f"recorded {sum(1 for _ in f)} model calls of the agent in {AGENT_RECORDING}")


def main():
    parser = argparse.ArgumentParser(description="Make the public Phase 5 test data.")
    parser.add_argument("--record", metavar="MODEL", help="also record real answers from this model")
    parser.add_argument("--record-agent", metavar="MODEL", help="record the model calls of agent_judge.py")
    parser.add_argument("--cache", metavar="FOLDER", help="also write the diffs as a folder that judge.py --cache can read")
    args = parser.parse_args()
    os.makedirs("examples", exist_ok=True)
    with open("examples/judge_sample.jsonl", "w", encoding="utf-8") as f:
        for row in rows():
            f.write(json.dumps(row) + "\n")
    with open("examples/judge_diffs.json", "w", encoding="utf-8") as f:
        json.dump(diffs(), f, indent=1)
    print("wrote examples/judge_sample.jsonl and examples/judge_diffs.json")
    if args.cache:
        write_cache(args.cache)
        print("wrote", args.cache)
    if args.record_agent:
        record_agent(args.record_agent)
    if not args.record:
        return

    import tempfile
    from types import SimpleNamespace

    import judge
    import token_proxy
    server, path, engine, key_env, recording = GOOGLE if args.record.startswith("gemini-decision") else OLLAMA
    if os.path.exists(recording):
        os.remove(recording)
    with tempfile.TemporaryDirectory() as folder:
        write_cache(folder)
        meter = token_proxy.start(upstream=server, log=os.path.join(folder, "log.jsonl"), record=recording)
        judge.run(SimpleNamespace(
            sample="examples/judge_sample.jsonl", model=args.record, base_url=meter.url + path, api_key_env=key_env,
            engine=engine, answer="yesno", experiment="record", thinking=False,
            effort=None, max_tokens=None, limit=None, skip=0, timeout=120, retries=2,
            min_batch=1, max_batch=8, cache=folder, out=os.path.join(folder, "judged")))
        with open(os.path.join(folder, "judged.jsonl"), encoding="utf-8") as f:
            for row in sorted(map(json.loads, f), key=lambda r: r["key"]):
                print(f"  {row['title']:16s} {row['label']:12s} P(undone) {row['llm_probability']:.2f}")
        meter.shutdown()
    with open(recording, encoding="utf-8") as f:
        print(f"recorded {sum(1 for _ in f)} real answers from {args.record} in {recording}")


if __name__ == "__main__":
    main()
