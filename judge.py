"""Phase 5, step 3: ask a language model how likely each edit is to be undone.

Start the model server and the token meter first (two terminals):
    ~/ollama/bin/ollama serve
    python token_proxy.py --upstream http://127.0.0.1:11434 --log out/judge/proxy.jsonl
Then judge the sample:
    python judge.py --sample out/judge/sample.jsonl --model qwen3:4b \
        --base-url http://127.0.0.1:8088/v1 --experiment main --out out/judge/main

For Gemini, put the key in the environment (never in a file in this repo):
    python judge.py ... --model gemini-3.1-flash-lite --api-key-env GEMINI_API_KEY \
        --base-url http://127.0.0.1:8088/v1beta/openai      (meter --upstream https://generativelanguage.googleapis.com)

Two ways to call the model, on purpose:
  --engine decision      Beam 2.78's typed decision models: a yes/no question whose
                         answer is a probability. Our adapter is ChatDecisionModel below.
  --engine runinference  Beam's RunInference with its OpenAI handler: batches, and
                         retries a whole batch if one request in it fails.
Writes <out>.jsonl (one judged edit per line), <out>.errors.jsonl and
<out>.metrics.json (everything Beam itself measured).
"""

import argparse
import json
import logging
import math
import os
import re
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field

import apache_beam as beam
from apache_beam.ml.inference.base import KeyedModelHandler, RunInference
from apache_beam.ml.inference.decision import (BooleanAnswer, BooleanQuestion, DecisionModel,
                                               DecisionResponse, EvaluateDecisions)
from apache_beam.options.pipeline_options import PipelineOptions

from diffs import CACHE, FetchDiff

QUESTION = "will_be_reverted"
READ = ("You judge edits to English Wikipedia. You get an article title and what one edit changed. "
        "Lines starting with + were added, lines starting with - were removed. In lines starting with ~, "
        "[-...-] was removed and {+...+} was added. Lines starting with > were moved. ")
SIGNS = ("Common reasons editors undo an edit: vandalism, jokes or insults, test edits, nonsense, "
         "removing content without reason, unsourced or false claims, promotion or spam links, broken wiki markup. "
         "Usually kept: typo and grammar fixes, formatting and link fixes, adding sourced facts, categories, "
         "maintenance by experienced editors. ")

# Two ways to get a probability out of the model:
#   yesno   it answers "yes" or "no", and we read how sure it was from the
#           probabilities of those two words (smooth scores, very few tokens)
#   number  it writes a score itself (small models only use a handful of values)
# In both, JSON mode plus "reasoning_effort": "none" keeps Ollama from thinking
# out loud; with only one of the two, it still thinks and spends the tokens.
YESNO_SCHEMA = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {
    "type": "object", "properties": {"undo": {"type": "string", "enum": ["yes", "no"]}}, "required": ["undo"]}}}
ANSWERS = {
    "yesno": (READ + SIGNS + 'Will another editor undo this edit within 6 hours? '
              'Answer only with JSON: {"undo": "yes"} or {"undo": "no"}.',
              {"temperature": 0, "max_tokens": 12, "reasoning_effort": "none", "logprobs": True,
               "top_logprobs": 20, "response_format": YESNO_SCHEMA}),
    "number": (READ + SIGNS + "First say in one short sentence what the edit does and whether it looks like a good "
               "change. Then rate from 0 to 100 how likely another editor is to undo it within 6 hours. "
               'Answer only with JSON: {"reason": "<one short sentence>", "score": <0 to 100>}',
               {"temperature": 0, "max_tokens": 200, "reasoning_effort": "none", "response_format": {"type": "json_object"}}),
}
THINKING = {"temperature": 0, "max_tokens": 4000}


def prompt_for(row):
    return f"Article: {row['title']}\n\nThe edit:\n{row['diff'] or '(no visible text change)'}"


def parse_verdict(text):
    """The model's answer -> (probability 0-1, reason). Raises ValueError if unusable."""
    match = re.search(r"\{.*\}", text or "", flags=re.S)
    if not match:
        raise ValueError(f"no JSON in the answer: {(text or '')[:80]!r}")
    answer = json.loads(match.group(0))
    is_score = "probability" not in answer                       # a 0-100 score, so 1 means 1%
    value = answer.get("score") if is_score else answer["probability"]
    if isinstance(value, str):
        value = float(value.strip().rstrip("%")) / (100 if value.strip().endswith("%") else 1)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"no probability in the answer: {str(answer)[:80]}")
    if is_score or 1 < value <= 100:
        value /= 100                                  # "probability": 85 meant 85%
    if not 0 <= value <= 1:
        raise ValueError(f"probability out of range: {value}")
    return float(value), str(answer.get("reason", ""))[:300]


def yes_probability(completion):
    """How strongly the model leaned to "yes" over "no" (0 to 1), at the word it answered with."""
    tokens = getattr(getattr(completion.choices[0], "logprobs", None), "content", None) or []
    for token in reversed(tokens):                    # the answer is at the end
        if token.token.strip().lower() in ("yes", "no"):
            mass = {"yes": 0.0, "no": 0.0}
            for option in token.top_logprobs:
                word = option.token.strip().lower()
                if word in mass:
                    mass[word] += math.exp(option.logprob)
            if sum(mass.values()):
                return mass["yes"] / sum(mass.values())
    raise ValueError("no yes/no answer with probabilities")


def read_answer(completion, answer):
    """-> (probability the edit is undone, the model's reason if it gave one)"""
    try:
        if answer == "yesno":
            return yes_probability(completion), ""
        return parse_verdict(completion.choices[0].message.content)
    except ValueError as error:
        if getattr(completion.choices[0], "finish_reason", None) == "length":     # paid for, but no use
            raise ValueError(f"cut off at the token limit after {completion.usage.completion_tokens} tokens") from error
        raise


def usage_of(completion):
    """Token counts in the same shape as token_proxy.read_usage."""
    usage = getattr(completion, "usage", None)
    if usage is None:
        return {}
    details = getattr(usage, "completion_tokens_details", None)
    return {"prompt": usage.prompt_tokens, "completion": usage.completion_tokens, "total": usage.total_tokens,
            "reasoning": getattr(details, "reasoning_tokens", None) if details else None}


# ------------------------------------------------ way 1: typed decision model

@dataclass(frozen=True)
class JudgeResponse(DecisionResponse):
    """Beam's DecisionResponse has no field for tokens or reasons, so we add them."""
    reasons: Mapping[str, str] = field(default_factory=dict)
    usage: Mapping[str, typing.Any] = field(default_factory=dict)


class ChatDecisionModel(DecisionModel):
    """Answers yes/no questions with any OpenAI-compatible chat server.

    Works with Ollama, vLLM, Gemini's OpenAI endpoint and others: only the base
    URL changes. The key is read from an environment variable on the worker, so
    it is never saved in the pipeline graph.
    """

    def __init__(self, model, base_url, api_key_env=None, request_args=None, timeout=120,
                 retries=5, experiment="", answer="yesno"):
        self.model, self.base_url, self.api_key_env = model, base_url, api_key_env
        self.answer, self.request_args = answer, dict(request_args or ANSWERS[answer][1])
        self.timeout, self.retries, self.experiment = timeout, retries, experiment
        self._client = None

    def __enter__(self):
        from openai import OpenAI
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else "not-needed"
        if not key:
            raise RuntimeError(f"set the {self.api_key_env} environment variable first")
        self._client = OpenAI(base_url=self.base_url, api_key=key, timeout=self.timeout,
                              max_retries=self.retries,
                              default_headers={"X-Experiment": self.experiment})
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._client is not None:
            self._client.close()
            self._client = None

    def __getstate__(self):
        return {**self.__dict__, "_client": None}    # clients can't be sent to workers

    def evaluate(self, state, questions):
        answers, reasons, usage, reply = {}, {}, {}, None
        for name, question in questions.items():
            if not isinstance(question, BooleanQuestion):
                raise TypeError(f"only yes/no questions are supported, not {type(question).__name__}")
            reply = self._client.chat.completions.create(
                model=self.model, **self.request_args,
                messages=[{"role": "system", "content": question.instructions},
                          {"role": "user", "content": state["prompt"]}])
            probability, reasons[name] = read_answer(reply, self.answer)
            answers[name] = BooleanAnswer(probability)
            for kind, count in usage_of(reply).items():
                if count is not None:
                    usage[kind] = usage.get(kind, 0) + count
        return JudgeResponse(answers=answers, model=reply.model, provider=self.base_url,
                             request_id=reply.id, reasons=reasons, usage=usage)


def decision_row(result):
    row = {k: v for k, v in result.state.items() if k not in ("prompt", "diff")}
    response = result.response
    return {**row, "llm_probability": response.answers[QUESTION].probability,
            "llm_reason": response.reasons[QUESTION], "llm_model": response.model,
            "llm_usage": dict(response.usage), "llm_ms": round(result.latency_ms)}


def error_row(failed):
    row, error = failed
    return {"key": row["key"], "error": str(error)[:500]}


# --------------------------------------------------- way 2: RunInference

def answer_row(element, answer):
    """(key, {"row": [row], "answer": [PredictionResult]}) -> judged rows."""
    _, groups = element
    for row, prediction in zip(groups["row"], groups["answer"]):
        row = {k: v for k, v in row.items() if k not in ("prompt", "diff")}
        completion = prediction.inference
        try:
            probability, reason = read_answer(completion, answer)
        except (ValueError, AttributeError) as error:
            yield beam.pvalue.TaggedOutput("errors", {"key": row["key"], "error": repr(error)[:500]})
            continue
        yield {**row, "llm_probability": probability, "llm_reason": reason, "llm_model": completion.model,
               "llm_usage": usage_of(completion), "llm_ms": None}


def openai_handler(model, base_url, timeout, retries, experiment, min_batch=1, max_batch=8):
    from apache_beam.ml.inference.openai_inference import OpenAIModelHandler, chat_completion_from_string
    return OpenAIModelHandler(
        model_name=model, request_fn=chat_completion_from_string, base_url=base_url,
        min_batch_size=min_batch, max_batch_size=max_batch, num_retries=retries,
        client_args={"timeout": timeout, "default_headers": {"X-Experiment": experiment}})


# ------------------------------------------------------------ the pipeline

def prepare(p, sample_path, cache=CACHE, limit=None, skip=0):
    rows = p | "Read sample" >> beam.io.ReadFromText(sample_path) | "Parse" >> beam.Map(json.loads)
    if limit or skip:
        with open(sample_path, encoding="utf-8") as f:
            lines = f.readlines()[skip:skip + limit if limit else None]
        wanted = {json.loads(line)["key"] for line in lines}
        rows = rows | "These rows only" >> beam.Filter(lambda r, keys: r["key"] in keys, wanted)
    fetched = rows | "Fetch diff" >> beam.ParDo(FetchDiff(cache)).with_outputs("unreadable", main="readable")
    prompts = fetched.readable | "Build prompt" >> beam.Map(lambda r: {**r, "prompt": prompt_for(r)})
    return prompts, fetched.unreadable


def judge_with_decisions(rows, model, instructions=ANSWERS["yesno"][0]):
    good, bad = (rows | "Ask the model" >> EvaluateDecisions(
        model, {QUESTION: BooleanQuestion(instructions)}).with_exception_handling())
    return good | "Judged row" >> beam.Map(decision_row), bad | "Error row" >> beam.Map(error_row)


def judge_with_runinference(rows, handler, request_args, instructions, answer):
    keyed = rows | "Key rows" >> beam.Map(lambda r: (r["key"], r))
    answers = (rows | "Prompt per edit" >> beam.Map(lambda r: (r["key"], r["prompt"]))
               | "RunInference" >> RunInference(KeyedModelHandler(handler),
                                                inference_args={"system": instructions, **request_args}))
    judged = ({"row": keyed, "answer": answers} | "Join answers" >> beam.CoGroupByKey()
              | "Judged row" >> beam.FlatMap(answer_row, answer).with_outputs("errors", main="judged"))
    return judged.judged, judged.errors


def metric_rows(result):
    """Every counter and distribution Beam kept for this run (level C)."""
    query = result.metrics().query()
    rows = [{"kind": "counter", "name": m.key.metric.name, "step": m.key.step, "value": m.result}
            for m in query["counters"]]
    rows += [{"kind": "distribution", "name": m.key.metric.name, "step": m.key.step,
              "count": m.result.count, "sum": m.result.sum, "min": m.result.min, "max": m.result.max}
             for m in query["distributions"]]
    return sorted(rows, key=lambda r: (r["name"], r["step"]))


def run(args, beam_args=()):
    instructions, request_args = ANSWERS[args.answer]
    request_args = dict(THINKING if args.thinking else request_args)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    p = beam.Pipeline(options=PipelineOptions(list(beam_args)))
    rows, unreadable = prepare(p, args.sample, args.cache, args.limit, args.skip)
    if args.engine == "decision":
        judged, errors = judge_with_decisions(rows, ChatDecisionModel(
            args.model, args.base_url, args.api_key_env, request_args, args.timeout, args.retries, args.experiment,
            args.answer), instructions)
    else:
        # The handler reads OPENAI_API_KEY on the worker; the key is never in the graph.
        os.environ["OPENAI_API_KEY"] = os.environ.get(args.api_key_env or "", "") or "not-needed"
        judged, errors = judge_with_runinference(rows, openai_handler(
            args.model, args.base_url, args.timeout, args.retries, args.experiment,
            args.min_batch, args.max_batch), request_args, instructions, args.answer)
    errors = (errors, unreadable) | "All errors" >> beam.Flatten()
    for name, rows_out in (("", judged), (".errors", errors)):
        (rows_out | f"JSON{name}" >> beam.Map(json.dumps, ensure_ascii=False)
         | f"Write{name}" >> beam.io.WriteToText(args.out + name, file_name_suffix=".jsonl",
                                                 shard_name_template=""))
    result = p.run()
    result.wait_until_finish()
    metrics = metric_rows(result)
    with open(args.out + ".metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    # The settings of this run, for token_report.py (the key's NAME at most, never the key).
    kept = ("experiment", "engine", "answer", "model", "base_url", "api_key_env", "thinking", "limit", "skip",
            "timeout", "retries", "min_batch", "max_batch", "sample")
    with open(args.out + ".run.json", "w", encoding="utf-8") as f:
        json.dump({**{k: getattr(args, k) for k in kept}, "max_tokens": request_args["max_tokens"]}, f, indent=1)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Judge a sample of edits with a language model.")
    parser.add_argument("--sample", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True, help="usually the token meter, http://127.0.0.1:8088/v1")
    parser.add_argument("--api-key-env", help="name of the environment variable holding the key (not the key!)")
    parser.add_argument("--engine", choices=["decision", "runinference"], default="decision")
    parser.add_argument("--experiment", default="main", help="label for the token meter's log")
    parser.add_argument("--answer", choices=sorted(ANSWERS), default="yesno",
                        help="yesno: read the probability of the words yes/no; number: the model writes a score")
    parser.add_argument("--thinking", action="store_true",
                        help="let the model think first (many more tokens; use with --answer number)")
    parser.add_argument("--limit", type=int, help="judge only N rows of the sample")
    parser.add_argument("--skip", type=int, default=0, help="start after this many rows (to run in parts)")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--cache", default=CACHE)
    parser.add_argument("--out", required=True, help="output prefix, e.g. out/judge/main")
    args, beam_args = parser.parse_known_args()
    if args.api_key_env and not os.environ.get(args.api_key_env):
        parser.error(f"set the {args.api_key_env} environment variable first (it's not set)")

    metrics = run(args, beam_args)
    with open(args.out + ".jsonl", encoding="utf-8") as f:
        judged = sum(1 for _ in f)
    with open(args.out + ".errors.jsonl", encoding="utf-8") as f:
        failed = sum(1 for _ in f)
    print(f"judged {judged} edits, {failed} without a usable answer; Beam kept {len(metrics)} metrics")
    print("wrote", args.out + ".jsonl")


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    main()
