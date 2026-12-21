"""Phase 5, step 6: the same question, asked by an agent that looks each edit up itself.

    pip install -r requirements-agent.txt
    python token_proxy.py --upstream https://generativelanguage.googleapis.com --log out/agent/meter.jsonl
    python agent_judge.py --sample out/judge/sample.jsonl --model gemini-3.5-flash-lite --limit 24 \
        --base-url http://127.0.0.1:8088 --meter out/agent/meter.jsonl --out out/agent/agent

The agent is built with Google's Agent Development Kit (ADK) and has one read-only tool,
get_edit. It is told only the edit's key, so it has to call the tool first: one question
becomes several model calls. Beam runs it with its own agent handler, which returns the
final text and drops the token counts of those calls.

count_tokens() below is a way around that: ADK calls it after every model call, and it
adds the counts to ordinary Beam metrics. The run ends by comparing three numbers: what
the provider counted, what Beam's handler returns, and what count_tokens() kept.

The key is read from GEMINI_API_KEY (never put it in a file in this repo).
"""

import argparse
import json
import logging
import os

import apache_beam as beam
from apache_beam.metrics import Metrics
from apache_beam.ml.inference.agent_development_kit import ADKAgentModelHandler
from apache_beam.ml.inference.base import KeyedModelHandler, RunInference
from apache_beam.options.pipeline_options import PipelineOptions

from diffs import CACHE, Unreadable, compare, format_diff
from judge import READ, SIGNS, metric_rows, parse_verdict

INSTRUCTION = (READ + SIGNS + "You are given the key of one edit. Call get_edit once to see it. Then rate from 0 to 100 how "
               "likely another editor is to undo it within 6 hours. "
               'Answer only with JSON: {"reason": "<one short sentence>", "score": <0 to 100>}')


def count_tokens(callback_context, llm_response):
    """ADK calls this after every model call. Beam's handler drops these numbers, so we keep them.

    Output is total minus input, because that includes thinking tokens.
    """
    Metrics.counter("agent", "model_calls").inc()
    usage = llm_response.usage_metadata
    if usage and usage.prompt_token_count and usage.total_token_count:
        Metrics.counter("agent", "num_input_tokens").inc(usage.prompt_token_count)
        Metrics.counter("agent", "num_output_tokens").inc(usage.total_token_count - usage.prompt_token_count)


class EditAgent:
    """Builds the agent on the worker, because clients and tools can't be sent there."""

    def __init__(self, model, base_url, sample, cache=CACHE, experiment="agent", attempts=1):
        self.model, self.base_url, self.sample, self.cache = model, base_url, sample, cache
        self.experiment, self.attempts = experiment, attempts

    def __call__(self):
        from google.adk.agents import LlmAgent
        from google.adk.models.google_llm import Gemini
        from google.genai import types
        with open(self.sample, encoding="utf-8") as f:
            edits = {row["key"]: row for row in map(json.loads, f)}

        def get_edit(edit: str) -> dict:
            """Look up one Wikipedia edit: the article's title and what the edit changed.

            Args:
                edit: the edit's key, for example "enwiki:1392256110".
            """
            row = edits.get(edit)
            if row is None:
                return {"error": "there is no such edit"}
            try:
                changes = format_diff(compare(row["parent_id"], row["rev_id"], self.cache))
            except Unreadable as reason:
                return {"error": str(reason)}
            return {"title": row["title"], "changes": changes or "(no visible text change)"}

        return LlmAgent(
            name="edit_judge", instruction=INSTRUCTION, tools=[get_edit], after_model_callback=count_tokens,
            generate_content_config=types.GenerateContentConfig(temperature=0),
            model=Gemini(model=self.model, base_url=self.base_url,
                         client_kwargs={"http_options": {"headers": {"X-Experiment": self.experiment}}},
                         retry_options=types.HttpRetryOptions(attempts=self.attempts, initial_delay=5, max_delay=60)))


def agent_row(element):
    """(key, {"row": [row], "answer": [PredictionResult]}) -> a judged row, or an error row."""
    key, groups = element
    if not groups["answer"]:
        yield beam.pvalue.TaggedOutput("errors", {"key": key, "error": "no answer: an agent in its batch failed"})
        return
    prediction = groups["answer"][0]
    try:
        probability, reason = parse_verdict(prediction.inference)
    except ValueError as error:
        yield beam.pvalue.TaggedOutput("errors", {"key": key, "error": repr(error)[:500]})
        return
    yield {**groups["row"][0], "llm_probability": probability, "llm_reason": reason, "llm_model": prediction.model_id,
           "llm_usage": {}}                           # Beam's agent handler doesn't tell us


def run(args, beam_args=()):
    with open(args.sample, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][args.skip:args.skip + args.limit]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    agent = EditAgent(args.model, args.base_url, args.sample, args.cache, args.experiment, args.attempts)
    p = beam.Pipeline(options=PipelineOptions(list(beam_args)))
    keyed = p | "Sample rows" >> beam.Create(rows) | "Key rows" >> beam.Map(lambda r: (r["key"], r))
    # One agent that fails takes its whole batch with it; without this it would stop the pipeline.
    answers, _ = (keyed | "Question" >> beam.Map(lambda kv: (kv[0], f"How likely is the edit {kv[0]} to be undone?"))
                  | "Run the agent" >> RunInference(KeyedModelHandler(ADKAgentModelHandler(
                      agent=agent, min_batch_size=args.batch, max_batch_size=args.batch))).with_exception_handling())
    judged = ({"row": keyed, "answer": answers} | "Join answers" >> beam.CoGroupByKey()
              | "Judged row" >> beam.FlatMap(agent_row).with_outputs("errors", main="judged"))
    for name, rows_out in (("", judged.judged), (".errors", judged.errors)):
        (rows_out | f"JSON{name}" >> beam.Map(json.dumps, ensure_ascii=False)
         | f"Write{name}" >> beam.io.WriteToText(args.out + name, file_name_suffix=".jsonl", shard_name_template=""))
    result = p.run()
    result.wait_until_finish()
    metrics = metric_rows(result)
    with open(args.out + ".metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    return metrics


def summarize(metrics, meter_rows, asked, judged):
    """The three views of one agent run: the provider's, Beam's handler's and count_tokens()'s."""
    answered = [r["usage"] for r in meter_rows if r["status"] == 200]
    kept = {m["name"]: m["value"] for m in metrics if m["kind"] == "counter"}
    return {"edits": asked, "judged": judged, "model_calls": len(answered), "refused": len(meter_rows) - len(answered),
            "provider": {"input": sum(u["prompt"] for u in answered), "output": sum(u["total"] - u["prompt"] for u in answered)},
            "beam_handler": {"num_inferences": kept.get("num_inferences", 0), "tokens": "none"},
            "callback": {"model_calls": kept.get("model_calls", 0), "input": kept.get("num_input_tokens", 0),
                         "output": kept.get("num_output_tokens", 0)}}


def main():
    parser = argparse.ArgumentParser(description="Judge edits with an agent, and count what it really uses.")
    parser.add_argument("--sample", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True, help="usually the token meter, http://127.0.0.1:8088")
    parser.add_argument("--meter", help="the token meter's log, to compare with")
    parser.add_argument("--experiment", default="agent", help="label for the token meter's log")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1, help="agents per batch; they all run at the same time")
    parser.add_argument("--attempts", type=int, default=6, help="tries per model call (ADK's own default is 1)")
    parser.add_argument("--cache", default=CACHE)
    parser.add_argument("--out", required=True)
    args, beam_args = parser.parse_known_args()
    if not os.environ.get("GEMINI_API_KEY"):
        parser.error("set the GEMINI_API_KEY environment variable first (it's not set)")

    metrics = run(args, beam_args)
    with open(args.out + ".jsonl", encoding="utf-8") as f:
        judged = sum(1 for _ in f)
    print(f"judged {judged} of {args.limit} edits; wrote {args.out}.jsonl")
    if args.meter:
        with open(args.meter, encoding="utf-8") as f:
            mine = [r for r in map(json.loads, f) if r["experiment"] == args.experiment]
        summary = summarize(metrics, mine, args.limit, judged)
        with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    main()
