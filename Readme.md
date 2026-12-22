# Beam-Self-Reproduce

Wikipedia publishes every edit as a live stream, and some edits get undone (reverted) later. Wikimedia runs an ML model that scores how likely each edit is to be reverted, and the reverts show up later as tags on another stream.

This project reads both streams with [Apache Beam](https://beam.apache.org), waits to learn each edit's real outcome, and measures how good the model is. It then asks an LLM about the risky edits and counts what that costs in tokens.

My goal is to get to know Beam as a real user, and to help improve it.

## Design

```mermaid
flowchart LR
  S[Risk scores stream] --> B[Beam source]
  T[Revert tags stream] --> B
  B --> L["Label each edit<br/>(state + timer)"]
  L --> E["Evaluate<br/>precision, recall"]
  L -->|a sample| J["LLM judge<br/>RunInference"]
  J <--> P[Token proxy] <--> M[LLM provider]
```

| Part | How it uses Beam |
|---|---|
| **Source** ([wiki_source.py](wiki_source.py)) | An `UnboundedSource` over an HTTP stream. The checkpoint is the last event id, and the watermark follows the event time. It can also replay a recording. |
| **Labels** ([label_pipelines.py](label_pipelines.py)) | Two versions: `CoGroupByKey` for files, and keyed state with one event-time timer for streams. |
| **Evaluation** ([evaluate.py](evaluate.py)) | A `CombineFn` adds up the counts, per hour and per wiki. |
| **LLM judge** ([judge.py](judge.py)) | The same question through `RunInference`, Beam's decision models and an ADK agent ([agent_judge.py](agent_judge.py)). |
| **Token proxy** ([token_proxy.py](token_proxy.py)) | Not Beam. It sits in front of the provider and logs the tokens of every answer. |

## What I learned about Beam

- **Decide on the watermark, not when an event arrives.** Events can come in any order, so an earlier revert may still be on its way. The timer fires 1 ms after the deadline, because a watermark at time T still allows events from exactly T.
- **"Not reverted" needs proof.** If the recording doesn't cover the full 6 hours after an edit, its label is `unknown`. Otherwise the results would be biased.
- **Write it more than once.** Plain Python, bounded Beam and streaming Beam give the same label for all 52,677 edits of one recording.
- **A failed request can waste a whole batch.** `RunInference` sends the full batch again, and the answers that already arrived are thrown away.

## Results

**Wikimedia's model**, on 27,927 edits with a known outcome (4.17% were reverted):

| Alert when risk > | Precision | Recall |
|---:|---:|---:|
| 0.5 | 12.6% | 81.7% |
| 0.9 | 28.3% | 29.3% |

**With an LLM reading only the riskiest 14% of edits**, precision went from 22% to 53% on new data, and it caught at least as many reverts. I fixed the rule before looking at that data. [Full result](examples/alert_rule_result.md)

**Tokens**, for the same 16 edits on a provider that allows 10 requests a minute:

| Batch size | Answers from the provider | Tokens used | Tokens in my results | Beam shows |
|---:|---:|---:|---:|---|
| 8 | 32 | 13,523 | 6,501 | 16 inferences |
| 1 | 16 | 6,518 | 6,518 | 16 inferences |

Half of the tokens were wasted, and nothing in Beam's metrics showed it. I proposed [token usage metrics for RunInference](https://github.com/apache/beam/issues/42462) to make this visible. These are small runs on free plans, so they are examples and not benchmarks.

## Try it

No API key or private data needed. It runs the labels and the evaluation on a small made-up recording:

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

I use Beam 2.78 with Python on Linux (WSL). Each script explains its own options at the top.

## Known limits

- Two events can share the same stream id, so a restart can skip or repeat an edit.
- The source reads one connection and can't be split.
- The live labels keep state for 6 hours per edit, on one machine so far.
