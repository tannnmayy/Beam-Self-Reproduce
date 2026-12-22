"""Phase 5 tests. No network, no key, no GPU: the model's answers are real ones,
recorded once (examples/judge_recording.jsonl) and replayed by the token meter."""

import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import apache_beam as beam
import pytest
import requests
from apache_beam.testing.test_pipeline import TestPipeline as BeamTestPipeline
from apache_beam.testing.util import assert_that, equal_to

import confirm
import judge
import make_judge_fixture
import token_proxy
import token_report
from diffs import FetchDiff, format_diff
from evaluate import ConfusionCounts
from judge import parse_verdict
from judge_eval import (choose, combined_cascade, compare_ranking, fit_combination, precision_recall, ranking_by_band,
                        reweight, share_and_tokens)
from sample_edits import band_of, period_of, stratified_sample

SAMPLE, RECORDING, MODEL = "examples/judge_sample.jsonl", "examples/judge_recording.jsonl", "qwen3:4b"
GOOGLE_RECORDING, GOOGLE_MODEL = "examples/decision_recording.jsonl", "gemini-decision-2"


# ----------------------------------------------------------------- sampling

def label_rows(count, risk, label, hour):
    return [{"key": f"enwiki:{hour}-{risk}-{label}-{i}", "risk": risk, "label": label,
             "edit_time": f"2026-12-18T{hour}:00:00Z"} for i in range(count)]


def test_sample_weights_describe_every_edit():
    rows = (label_rows(100, 0.1, "not_reverted", "18") + label_rows(5, 0.1, "reverted", "18")
            + label_rows(50, 0.8, "not_reverted", "22") + label_rows(20, 0.8, "reverted", "22"))
    sizes = {("not_reverted", "0.0-0.3"): 10, ("reverted", "0.0-0.3"): 10,       # only 5 exist
             ("not_reverted", "0.7-0.9"): 10, ("reverted", "0.7-0.9"): 10}
    sample = stratified_sample(rows, sizes, seed=1)
    assert len(sample) == 10 + 5 + 10 + 10
    assert sum(r["weight"] for r in sample) == pytest.approx(len(rows))
    assert sum(r["weight"] for r in sample if r["label"] == "reverted") == pytest.approx(25)
    assert sample == stratified_sample(rows, sizes, seed=1)                       # same seed, same sample


def test_bands_and_periods():
    assert [band_of(r) for r in (0.0, 0.3, 0.31, 0.9, 0.95)] == ["0.0-0.3", "0.0-0.3", "0.3-0.5", "0.7-0.9", "0.9-1.0"]
    assert period_of("2026-12-18T20:59:59Z") == "early" and period_of("2026-12-18T21:00:00Z") == "late"


# -------------------------------------------------------------------- diffs

def test_format_diff_marks_changes_by_byte_position():
    lines = [{"type": 0, "text": "unchanged"}, {"type": 1, "text": "new line"}, {"type": 2, "text": "old line"},
             # "–" is 3 bytes in UTF-8: Wikipedia counts bytes, so slicing characters would be wrong
             {"type": 3, "text": "Smith –- guitar", "highlightRanges": [
                 {"start": 6, "length": 3, "type": 0}, {"start": 9, "length": 1, "type": 1}]}]
    assert format_diff(lines) == "+ new line\n- old line\n~ Smith {+–+}[---] guitar"


def test_format_diff_is_capped():
    text = format_diff([{"type": 1, "text": "x" * 5000}], limit=100)
    assert text.startswith("+ xxx") and text.endswith("[4,902 more characters not shown]")


def test_hidden_edits_are_reported_separately(tmp_path):
    # Wikipedia answers 403 for edits that administrators hid; compare() remembers that.
    (tmp_path / "1-2.json").write_text('{"unreadable": "Wikipedia answered 403 (hidden or deleted)"}', encoding="utf-8")
    (tmp_path / "3-4.json").write_text('[{"type": 1, "text": "fine"}]', encoding="utf-8")
    rows = [{"key": "enwiki:2", "parent_id": 1, "rev_id": 2}, {"key": "enwiki:4", "parent_id": 3, "rev_id": 4}]
    with BeamTestPipeline() as p:
        out = p | beam.Create(rows) | beam.ParDo(FetchDiff(str(tmp_path))).with_outputs("unreadable", main="readable")
        assert_that(out.readable | beam.Map(lambda r: (r["key"], r["diff"])), equal_to([("enwiki:4", "+ fine")]), label="ok")
        assert_that(out.unreadable | "Keys" >> beam.Map(lambda r: r["key"]), equal_to(["enwiki:2"]), label="hidden")


# ----------------------------------------------------------------- verdicts

@pytest.mark.parametrize("answer, probability", [
    ('{"probability": 0.3, "reason": "ok"}', 0.3),
    ('```json\n{"reason": "first", "probability": 0.8}\n```', 0.8),
    ('{"probability": "85%"}', 0.85),
    ('{"probability": 85}', 0.85),
    ('{"score": 40, "reason": "0-100"}', 0.4),
    ('{"reason": "a typo fix", "score": 1}', 0.01),      # 1 out of 100, not certain
    ('{"score": 0}', 0.0),
    ('{"score": "85%"}', 0.85),
    ('{"probability": "0.5%"}', 0.005),
])
def test_verdict_formats(answer, probability):
    assert parse_verdict(answer)[0] == pytest.approx(probability)


@pytest.mark.parametrize("answer", ["", "I think it's fine.", '{"reason": "no number"}', '{"probability": 400}',
                                    '{"probability": true}'])
def test_unusable_verdicts_are_errors(answer):
    with pytest.raises(ValueError):
        parse_verdict(answer)


def completion(*tokens):
    """The part of a chat answer that carries token probabilities."""
    def one(word, options):
        return SimpleNamespace(token=word, top_logprobs=[SimpleNamespace(token=t, logprob=math.log(p)) for t, p in options])
    return SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(content=[one(*t) for t in tokens]))])


def test_yes_probability_adds_up_all_spellings():
    # At the answer the model gave "no" (0.3), but "yes" (0.2) and "Yes" (0.1) add up to the same.
    answer = completion(('"undo": ', [(" yes", 0.9)]), ("no", [("no", 0.3), ("yes", 0.2), (" Yes", 0.1), ("The", 0.4)]))
    assert judge.yes_probability(answer) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        judge.yes_probability(completion(("maybe", [("maybe", 0.9)])))


def test_a_cut_off_answer_says_what_it_cost():
    # Thinking can use up the whole token limit before the answer starts.
    cut_off = SimpleNamespace(usage=SimpleNamespace(completion_tokens=4000),
                              choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content=""))])
    with pytest.raises(ValueError, match="cut off at the token limit after 4000 tokens"):
        judge.read_answer(cut_off, "number")


# --------------------------------------------------------------- evaluation

def test_weighted_counts_by_hand():
    rows = [{"risk": 0.9, "label": "reverted", "weight": 2.0}, {"risk": 0.8, "label": "not_reverted", "weight": 6.0},
            {"risk": 0.1, "label": "reverted", "weight": 3.0}, {"risk": 0.2, "label": "not_reverted", "weight": 10.0}]
    fn = ConfusionCounts((0.5,))
    acc = fn.create_accumulator()
    for row in rows:
        acc = fn.add_input(acc, row)
    t = fn.extract_output(acc)["thresholds"][0]
    # alerts 2 + 6 = 8, of which 2 reverted; reverts 2 + 3 = 5, of which 2 caught
    assert (t["precision"], t["recall"]) == (0.25, 0.4)


def test_cascade_reads_only_the_middle():
    base = {"weight": 1.0, "llm_usage": {"total": 200}}
    rows = [{**base, "risk": 0.95, "llm_probability": 0.0, "label": "reverted"},      # above the range: alert
            {**base, "risk": 0.60, "llm_probability": 0.9, "label": "reverted"},      # LLM says yes
            {**base, "risk": 0.70, "llm_probability": 0.1, "label": "not_reverted"},  # LLM clears it
            {**base, "risk": 0.10, "llm_probability": 0.9, "label": "not_reverted"}]  # below: never read
    assert precision_recall(rows, "cascade", (0.5, 0.9, 0.5)) == (1.0, 1.0)
    assert precision_recall(rows, "wikimedia", 0.5) == (0.6667, 1.0)                  # without the LLM: 1 false alarm
    share, tokens = share_and_tokens(rows, "cascade", (0.5, 0.9, 0.5))
    assert (share, tokens) == (0.5, 100_000)                                          # 2 of 4 edits, 200 tokens each


def test_missing_verdicts_are_reweighted():
    sample = [{"period": "late", "band": "0.5-0.7", "label": "reverted", "weight": 4.0} for _ in range(5)]
    judged = [{**r, "n": i} for i, r in enumerate(sample[:4])]                       # one edit is missing
    assert sum(r["weight"] for r in reweight(judged, sample)) == pytest.approx(20.0)  # still stands for all 20


def test_combination_learns_which_score_to_trust():
    # Made-up edits where only the LLM's probability tells reverted from kept ones.
    rows = [{"risk": 0.6 + 0.001 * i, "llm_probability": 0.9 if i % 2 else 0.1, "weight": 1.0,
             "label": "reverted" if i % 2 else "not_reverted"} for i in range(40)]
    combined = fit_combination(rows, steps=500)
    assert combined.weights["llm"] > 1 > abs(combined.weights["wikimedia"])
    assert min(combined(r) for r in rows if r["label"] == "reverted") > max(
        combined(r) for r in rows if r["label"] == "not_reverted")


def test_a_frozen_rule_is_only_applied():
    # Made-up edits: above risk 0.7, only the LLM tells which ones were reverted.
    def edits(period):
        return [{"key": f"{period}-{i}", "period": period, "band": "0.7-0.9", "label": "reverted" if i % 4 == 0 else "not_reverted",
                 "risk": 0.71 + 0.001 * (i * 7 % 100), "llm_probability": 0.9 if i % 4 == 0 else 0.1, "weight": 1.0,
                 "llm_model": "m", "llm_usage": {"total": 100}} for i in range(80)]
    rule = confirm.freeze(edits("early"))
    before = json.dumps(rule)
    report = confirm.test(edits("late"), rule, rounds=50)
    assert json.dumps(rule) == before                                              # testing never changes the rule
    assert report["claim_holds"] and report["auc_combined_vs_wikimedia"]["ours"] == 1.0
    at_30 = report["levels"][1]
    assert at_30["rule"][0] == 1.0 and at_30["wikimedia"][0] < 0.5                 # no false alarms, against many
    useless = [{**r, "llm_probability": 0.5} for r in edits("late")]            # an LLM that knows nothing
    assert not confirm.test(useless, rule, rounds=50)["claim_holds"]


def test_choose_respects_the_recall_floor():
    rows = [{"risk": 0.9, "label": "reverted", "weight": 1.0}, {"risk": 0.6, "label": "reverted", "weight": 1.0},
            {"risk": 0.7, "label": "not_reverted", "weight": 1.0}]
    setting, precision, recall = choose(rows, "wikimedia", min_recall=1.0)
    assert recall == 1.0 and precision == pytest.approx(2 / 3, abs=1e-4) and setting < 0.6


def band_rows(band, risk, llm_is_right):
    """20 edits of one band and period; half were reverted. The risk score says nothing about which."""
    return [{"band": band, "period": "late", "weight": 2.0, "risk": risk, "label": "reverted" if i % 2 else "not_reverted",
             "llm_probability": (0.9 if i % 2 else 0.1) if llm_is_right else 0.5, "llm_usage": {"total": 100}}
            for i in range(20)]


def test_ranking_by_band_says_where_the_llm_helps():
    rows = band_rows("0.0-0.3", 0.2, llm_is_right=False) + band_rows("0.9-1.0", 0.95, llm_is_right=True)
    rows += [{**rows[0], "band": "0.3-0.5", "label": "not_reverted"}]              # one outcome only: skipped
    low, high = ranking_by_band(rows, rounds=50)
    assert (low["band"], low["llm"], low["wikimedia"], low["gain_95"]) == ("0.0-0.3", 0.5, 0.5, (0.0, 0.0))
    assert (high["band"], high["llm"], high["wikimedia"], high["gain_95"]) == ("0.9-1.0", 1.0, 0.5, (0.5, 0.5))


def test_two_judges_are_compared_on_the_same_edits():
    rows = [{**r, "other": 1 - r["llm_probability"]} for r in band_rows("0.9-1.0", 0.95, llm_is_right=True)]
    c = compare_ranking(rows, "llm_probability", "other", rounds=20)              # one always right, one always wrong
    assert (c["ours"], c["theirs"], c["gain"], c["gain_95"]) == (1.0, 0.0, 1.0, (1.0, 1.0))


def test_a_smaller_token_budget_reads_fewer_edits():
    rows = band_rows("0.5-0.7", 0.6, llm_is_right=True) + band_rows("0.9-1.0", 0.95, llm_is_right=True)
    rows = [{**r, "combined": r["llm_probability"]} for r in rows]
    wide, narrow = (combined_cascade(rows, rows, floor, targets=(0.4, 0.9), rounds=20) for floor in (0.5, 0.9))
    assert (wide["llm_reads_share"], wide["tokens_per_1000_edits"]) == (1.0, 100_000)
    assert (narrow["llm_reads_share"], narrow["tokens_per_1000_edits"]) == (0.5, 50_000)
    assert [v["recall_target"] for v in wide["levels"]] == [0.4, 0.9]
    assert [v["recall_target"] for v in narrow["levels"]] == [0.4]                 # half the reverts are below 0.9
    assert wide["levels"][0]["cascade"][0] == 1.0 and wide["levels"][0]["wikimedia"][0] == 0.5


# ----------------------------------------------- failures become error rows

class OneBadAnswer(judge.ChatDecisionModel):
    """Stands in for a model that answers every edit but one."""

    def __init__(self):
        super().__init__(model="test", base_url="http://unused")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def evaluate(self, state, questions):
        if state["key"] == "enwiki:2":
            raise ValueError("no JSON in the answer")
        return judge.JudgeResponse(answers={judge.QUESTION: judge.BooleanAnswer(0.25)}, model="test",
                                   provider="test", reasons={judge.QUESTION: "ok"}, usage={"total": 10})


def test_an_unusable_answer_is_reported_not_lost():
    rows = [{"key": f"enwiki:{i}", "prompt": "p", "diff": "d", "label": "reverted"} for i in range(4)]
    with BeamTestPipeline() as p:
        judged, errors = judge.judge_with_decisions(p | beam.Create(rows), OneBadAnswer())
        assert_that(judged | "Keys" >> beam.Map(lambda r: (r["key"], r["llm_probability"], r["llm_usage"]["total"])),
                    equal_to([("enwiki:0", 0.25, 10), ("enwiki:1", 0.25, 10), ("enwiki:3", 0.25, 10)]), label="good")
        assert_that(errors | "Error keys" >> beam.Map(lambda r: (r["key"], "no JSON" in r["error"])),
                    equal_to([("enwiki:2", True)]), label="bad")


# ----------------------------------------------- real answers, replayed

def settings(tmp_path, meter, engine, **changes):
    cache = tmp_path / "diffs"
    make_judge_fixture.write_cache(cache)
    return SimpleNamespace(**{**dict(
        sample=SAMPLE, model=MODEL, base_url=meter.url + "/v1", api_key_env=None, engine=engine, answer="yesno", experiment=engine,
        thinking=False, effort=None, max_tokens=None, limit=None, skip=0, timeout=30, retries=3, min_batch=1, max_batch=8, cache=str(cache),
        out=str(tmp_path / engine)), **changes})


def log_rows(meter):
    """The meter writes each log line just after sending the answer, so wait until all are there."""
    rows = []
    for _ in range(100):
        rows = token_report.load_lines(meter.log) if os.path.exists(meter.log) else []
        if len(rows) == meter.count:
            return rows
        time.sleep(0.05)
    raise AssertionError(f"{len(rows)} of {meter.count} requests logged")


def judged(args):
    with open(args.out + ".jsonl", encoding="utf-8") as f:
        return {row["key"]: row for row in map(json.loads, f)}


@pytest.fixture
def meter(tmp_path):
    if not os.path.exists(RECORDING):
        pytest.skip("no recording yet: python make_judge_fixture.py --record qwen3:4b")
    meter = token_proxy.start(log=str(tmp_path / "meter.jsonl"), replay=RECORDING)
    yield meter
    meter.shutdown()


def test_both_engines_give_the_recorded_answers(tmp_path, meter):
    decision, inference = settings(tmp_path, meter, "decision"), settings(tmp_path, meter, "runinference")
    judge.run(decision)
    judge.run(inference)
    a, b = judged(decision), judged(inference)
    assert len(a) == 8 and a.keys() == b.keys()
    assert all(a[k]["llm_probability"] == b[k]["llm_probability"] and 0 <= a[k]["llm_probability"] <= 1 for k in a)
    log = log_rows(meter)
    for args in (decision, inference):
        r = token_report.report_run(args.out, log)
        assert r["requests"] == r["answered"] == r["judged"] == 8 and r["wasted_tokens"] == 0
        assert r["A_tokens"]["total"] == r["B_tokens"]["total"] > 0
        assert r["answers_cut_off"] == 0


def test_a_failed_request_wastes_the_rest_of_its_batch(tmp_path):
    if not os.path.exists(RECORDING):
        pytest.skip("no recording yet")
    meter = token_proxy.start(log=str(tmp_path / "meter.jsonl"), replay=RECORDING, fail_nth=(2,))
    args = settings(tmp_path, meter, "runinference", min_batch=8, max_batch=8)
    judge.run(args)
    meter.shutdown()
    r = token_report.report_run(args.out, log_rows(meter))
    assert r["judged"] == 8 and r["errors"] == 0                    # the pipeline looks perfect...
    assert r["failed"] == {"429 (injected)": 1}
    assert r["answered"] > 8 and r["wasted_tokens"] > 0             # ...but paid for answers it threw away


def test_a_batch_that_never_succeeds_is_reported_not_lost(tmp_path):
    if not os.path.exists(RECORDING):
        pytest.skip("no recording yet")
    meter = token_proxy.start(log=str(tmp_path / "meter.jsonl"), replay=RECORDING, fail_nth=(2,))
    args = settings(tmp_path, meter, "runinference", min_batch=8, max_batch=8, retries=0)          # one try only
    judge.run(args)
    meter.shutdown()
    r = token_report.report_run(args.out, log_rows(meter))
    assert (r["judged"], r["errors"]) == (0, 8)                     # every edit is accounted for
    # Up to seven good answers, all thrown away. (The failure can cancel one that hasn't started yet.)
    assert 0 < r["answered"] <= 7 and r["wasted_share"] == 1.0


def test_googles_decision_model_gives_the_recorded_probabilities(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "not-a-real-key")
    meter = token_proxy.start(log=str(tmp_path / "meter.jsonl"), replay=GOOGLE_RECORDING)
    args = settings(tmp_path, meter, "gemini-decision", model=GOOGLE_MODEL, base_url=meter.url + "/v1beta", api_key_env="TEST_KEY")
    judge.run(args)
    meter.shutdown()
    rows = judged(args)
    assert len(rows) == 8 and all(0 <= r["llm_probability"] <= 1 for r in rows.values())
    r = token_report.report_run(args.out, log_rows(meter))
    assert r["A_tokens"] == r["B_tokens"] and r["A_tokens"]["total"] > 0 and r["A_tokens"]["completion"] == 0


def test_the_agents_hidden_tokens_can_be_counted(tmp_path, monkeypatch):
    pytest.importorskip("google.adk", reason="only for the agent: pip install -r requirements-agent.txt")
    import agent_judge
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    meter = token_proxy.start(log=str(tmp_path / "meter.jsonl"), replay=make_judge_fixture.AGENT_RECORDING)
    args = settings(tmp_path, meter, "agent", model="gemini-3.5-flash-lite", base_url=meter.url, limit=8, batch=1, attempts=1)
    metrics = agent_judge.run(args)
    meter.shutdown()
    rows = judged(args)
    assert len(rows) == 8 and all(r["llm_usage"] == {} for r in rows.values())     # Beam's handler tells us nothing
    s = agent_judge.summarize(metrics, log_rows(meter), 8, len(rows))
    assert s["model_calls"] == s["callback"]["model_calls"] == 16                   # two model calls behind each answer
    assert s["callback"]["input"] == s["provider"]["input"] > 0
    assert s["callback"]["output"] == s["provider"]["output"] > 0


def test_refusals_are_logged_without_account_details():
    groq = (b'{"error": {"message": "Rate limit reached for model `m` in organization `org_secret1` service tier `on_demand` '
            b'on requests per minute (RPM): Limit 10, Used 10, Requested 1. Please try again in 6s."}}')
    assert token_proxy.read_limit(groq, {"retry-after": "6"}) == {"hit": ["requests per minute (RPM): 10"], "wait_seconds": 6.0}
    gemini = (b'[{"error": {"details": [{"violations": [{"quotaId": "RequestsPerMinute-FreeTier", "quotaValue": "15"}]}, '
              b'{"retryDelay": "34.2s"}]}}]')
    assert token_proxy.read_limit(gemini, {}) == {"hit": ["RequestsPerMinute-FreeTier: 15"], "wait_seconds": 34.2}
    assert token_proxy.read_limit(b"busy", {"Retry-After": "Tue, 22 Dec 2026 07:28:00 GMT"}) == {"hit": [], "wait_seconds": None}


def test_the_meter_never_logs_keys_or_prompts(tmp_path, meter):
    body = {"model": MODEL, "messages": [{"role": "user", "content": "PRIVATE PROMPT"}]}
    requests.post(meter.url + "/v1/chat/completions", json=body, headers={"Authorization": "Bearer SECRET-KEY"}, timeout=10)
    (row,) = log_rows(meter)
    assert row["status"] == 404
    assert "SECRET-KEY" not in str(row) and "PRIVATE PROMPT" not in str(row)


def test_the_meter_changes_nothing_on_the_way(tmp_path):
    # A stand-in for a busy provider: "429, try again in 7 seconds". Callers need that header.
    seen = {}

    class Busy(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(headers=self.headers, body=self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(429)
            self.send_header("Retry-After", "7")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    busy = HTTPServer(("127.0.0.1", 0), Busy)
    threading.Thread(target=busy.serve_forever, daemon=True).start()
    meter = token_proxy.start(upstream=f"http://127.0.0.1:{busy.server_address[1]}", log=str(tmp_path / "meter.jsonl"))
    answer = requests.post(meter.url + "/v1/chat/completions", json={"model": MODEL}, timeout=10,
                           headers={"Authorization": "Bearer SECRET-KEY", "X-Experiment": "busy"})
    meter.shutdown()
    busy.shutdown()
    assert (answer.status_code, answer.headers["Retry-After"], answer.content) == (429, "7", b"{}")
    assert seen["headers"]["Authorization"] == "Bearer SECRET-KEY" and json.loads(seen["body"]) == {"model": MODEL}
    assert "X-Experiment" not in seen["headers"]                                   # our label stays with us
    (row,) = log_rows(meter)
    assert (row["source"], row["status"], row["usage"], row["experiment"]) == ("upstream", 429, None, "busy")
