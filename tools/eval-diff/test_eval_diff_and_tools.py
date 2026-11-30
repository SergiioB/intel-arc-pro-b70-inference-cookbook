#!/usr/bin/env python3
"""CPU-only end-to-end tests for eval_diff_and_tools.py using a mock OpenAI server."""

import json
import math
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import eval_diff_and_tools as edt  # noqa: E402

TOOL = ROOT / "eval_diff_and_tools.py"


def canonical_code(prompt):
    if "sort_and_dedupe" in prompt:
        return "def sort_and_dedupe(values):\n    return sorted(set(values))\n"
    if "moving_average" in prompt:
        return (
            "def moving_average(values, window):\n"
            "    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:\n"
            "        raise ValueError('window must be a positive integer')\n"
            "    return [sum(values[i:i + window]) / window for i in range(len(values) - window + 1)]\n"
        )
    raise AssertionError("unknown code prompt")


def logprob_rows(token, shifted=False):
    wrong = "5" if token == "4" else "no"
    if shifted:
        top = [
            {"token": wrong, "logprob": -0.20},
            {"token": token, "logprob": -2.00},
            {"token": "x", "logprob": -4.0},
            {"token": "y", "logprob": -5.0},
            {"token": "z", "logprob": -6.0},
        ]
    else:
        top = [
            {"token": token, "logprob": -0.20},
            {"token": wrong, "logprob": -3.00},
            {"token": "x", "logprob": -4.0},
            {"token": "y", "logprob": -5.0},
            {"token": "z", "logprob": -6.0},
        ]
    sampled_logprob = -2.00 if shifted else -0.20
    return [{"token": token, "logprob": sampled_logprob, "top_logprobs": top}]


def completion(content="", tool_calls=None, logprobs=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    choice = {"index": 0, "message": message, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = {"content": logprobs}
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "mock-model",
        "choices": [choice],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


class MockOpenAIHandler(BaseHTTPRequestHandler):
    behavior_mode = "baseline"

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            response = self.answer(body)
        except Exception as exc:  # test server must make failures visible in the client
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
            return
        data = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def answer(self, body):
        messages = body.get("messages") or []
        current_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                current_user = msg.get("content", "")
                break

        if any(msg.get("role") == "tool" for msg in messages):
            first_user = messages[0].get("content", "") if messages else ""
            scenario = next((x for x in edt.TOOL_SCENARIOS if x["user"] == first_user), None)
            self.assert_scenario(scenario)
            result = next(iter(scenario.get("tool_results", {"result": {}}).values()), {})
            return completion("Result: " + json.dumps(result, sort_keys=True))

        scenario = next((x for x in edt.TOOL_SCENARIOS if x["user"] == current_user), None)
        if scenario is not None:
            if not scenario["expected_calls"]:
                return completion("NO_TOOL_APPLIES")
            expected = scenario["expected_calls"][0]
            args = json.loads(json.dumps(expected["arguments"]))
            if self.behavior_mode == "candidate" and scenario["id"] == "tool.calendar.array_exact":
                args["reminder_minutes"] = 15  # deliberate regression: strict argument preservation must fail
            call = {
                "id": "call_" + expected["name"],
                "type": "function",
                "function": {"name": expected["name"], "arguments": json.dumps(args, separators=(",", ":"))},
            }
            return completion("", [call], finish="tool_calls")

        exact = next((x for x in edt.EXACT_ITEMS if x["prompt"] == current_user), None)
        if exact is not None:
            if exact["checker"] == "json_exact":
                return completion(json.dumps(exact["expected"], separators=(",", ":")))
            return completion(str(exact["expected"]))

        code = next((x for x in edt.CODE_ITEMS if x["prompt"] == current_user), None)
        if code is not None:
            return completion(canonical_code(current_user))

        multi = next((x for x in edt.MULTITURN_ITEMS if x["turns"][-1] == current_user), None)
        if multi is not None:
            if multi["checker"] in {"json_exact", "json_exact_ordered"}:
                return completion(json.dumps(multi["expected"], separators=(",", ":")))
            return completion(str(multi["expected"]))
        if current_user in {"Remember this exact state: codeword ORANGE-739, mode silent. Do not repeat it yet.",
                            "Also remember that when I write REPORT, you must answer exactly 'ORANGE-739 silent complete' with no other text.",
                            "Store this JSON state exactly: {\"job\":\"kernel\",\"passed\":18,\"failed\":2}. Do not output it yet.",
                            "Update the state in memory: passed becomes 19 and failed becomes 1. Do not output it yet.",
                            "Start a hidden counter at 10. Do not report it yet.",
                            "Add 7, subtract 3, then multiply by 2. Do not report intermediate values."}:
            return completion("stored")

        probe = next((x for x in edt.LOGPROB_PROBES if x["prompt"] == current_user), None)
        if probe is not None:
            if probe["id"] == "logprob.probe.arith":
                token, text = "4", "4"
            elif probe["id"] == "logprob.probe.yesno":
                token, text = "yes", "yes"
            elif probe["id"] == "logprob.probe.country":
                token, text = "France", "France"
            else:
                token, text = "{}", "{}"
            return completion(text, logprobs=logprob_rows(token, shifted=(self.behavior_mode == "candidate")))

        raise AssertionError("mock server received unknown prompt: " + current_user[:160])

    @staticmethod
    def assert_scenario(scenario):
        if scenario is None:
            raise AssertionError("tool synthesis for unknown scenario")


def make_server(mode):
    class Handler(MockOpenAIHandler):
        behavior_mode = mode

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


def run_cli(args, expect=0):
    proc = subprocess.run([sys.executable, str(TOOL)] + args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != expect:
        raise AssertionError(f"rc {proc.returncode}, expected {expect}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc


class EvalDiffEndToEndTest(unittest.TestCase):
    def test_run_baseline_battery_all_pass_and_diff_clean(self):
        server, url = make_server("baseline")
        try:
            with tempfile.TemporaryDirectory() as td:
                base = Path(td) / "baseline.json"
                proc = run_cli(["run", "--base-url", url, "--model", "mock-model", "--out", str(base), "--seed", "4242", "--sampling-mode", "greedy"])
                summary = json.loads(proc.stdout)
                self.assertEqual(summary["failed"], 0)
                doc = json.loads(base.read_text())
                self.assertEqual(doc["summary"]["total"], 26)
                self.assertEqual(doc["summary"]["passed"], 26)
                self.assertEqual(doc["summary"]["categories"]["tool"], {"total": 12, "passed": 12})
                lp = [x for x in doc["items"] if x["category"] == "logprob"]
                self.assertEqual(len(lp), 4)
                self.assertTrue(all(x.get("logprobs") for x in lp))

                out_json = Path(td) / "clean_diff.json"
                out_md = Path(td) / "clean_diff.md"
                proc = run_cli(["diff", "--baseline", str(base), "--candidate", str(base), "--out-json", str(out_json), "--out-md", str(out_md)])
                status = json.loads(proc.stdout)
                self.assertTrue(status["verdict_pass"])
                diff = json.loads(out_json.read_text())
                self.assertEqual(diff["broken_ids"], [])
                self.assertEqual(diff["fixed_ids"], [])
                self.assertEqual(diff["mcnemar"]["exact_two_sided_p"], 1.0)
                self.assertEqual(diff["logit_drift"]["top1_agreement"], 1.0)
                self.assertAlmostEqual(diff["logit_drift"]["mean_topk_kl"], 0.0, places=12)
        finally:
            server.shutdown()
            server.server_close()

    def test_diff_catches_broken_tool_call_and_logit_drift_fail_closed(self):
        base_server, base_url = make_server("baseline")
        cand_server, cand_url = make_server("candidate")
        try:
            with tempfile.TemporaryDirectory() as td:
                base = Path(td) / "baseline.json"
                cand = Path(td) / "candidate.json"
                run_cli(["run", "--base-url", base_url, "--model", "mock-baseline", "--out", str(base), "--seed", "4242", "--sampling-mode", "greedy"])
                run_cli(["run", "--base-url", cand_url, "--model", "mock-candidate", "--out", str(cand), "--seed", "4242", "--sampling-mode", "greedy"])
                cand_doc = json.loads(cand.read_text())
                self.assertEqual(cand_doc["summary"]["failed"], 1)
                failed = [x for x in cand_doc["items"] if not x["passed"]]
                self.assertEqual([x["id"] for x in failed], ["tool.calendar.array_exact"])
                self.assertIn("argument mismatch", failed[0]["details"]["tool_errors"][0])

                out_json = Path(td) / "diff.json"
                out_md = Path(td) / "diff_report.md"
                proc = run_cli([
                    "diff", "--baseline", str(base), "--candidate", str(cand),
                    "--out-json", str(out_json), "--out-md", str(out_md), "--max-mean-kl", "0.01",
                ], expect=1)
                status = json.loads(proc.stdout)
                self.assertFalse(status["verdict_pass"])
                diff = json.loads(out_json.read_text())
                self.assertEqual(diff["broken_ids"], ["tool.calendar.array_exact"])
                self.assertEqual(diff["fixed_ids"], [])
                self.assertEqual(diff["mcnemar"]["broken_baseline_pass_candidate_fail"], 1)
                self.assertEqual(diff["mcnemar"]["fixed_baseline_fail_candidate_pass"], 0)
                self.assertEqual(diff["mcnemar"]["exact_two_sided_p"], 1.0)
                self.assertGreater(diff["logit_drift"]["mean_topk_kl"], 0.01)
                self.assertLess(diff["logit_drift"]["top1_agreement"], 1.0)
                self.assertTrue(diff["verdict"]["broken_regression"])
                self.assertTrue(diff["verdict"]["mean_kl_threshold_exceeded"])
                row = next(x for x in diff["items"] if x["id"] == "tool.calendar.array_exact")
                self.assertIn("side_by_side_diff", row)
                md = out_md.read_text()
                self.assertIn("tool.calendar.array_exact", md)
                self.assertIn("BASE (JSON-escaped lines)", md)
                self.assertIn("mean top-k KL", md)
                self.assertIn("\"reminder_minutes\": 15", md)
                self.assertIn("argument mismatch", md)
        finally:
            base_server.shutdown()
            cand_server.shutdown()
            base_server.server_close()
            cand_server.server_close()

    def test_mcnemar_exact_values_and_kl_helper(self):
        self.assertEqual(edt.exact_mcnemar_p(0, 0), 1.0)
        self.assertEqual(edt.exact_mcnemar_p(1, 0), 1.0)
        self.assertAlmostEqual(edt.exact_mcnemar_p(5, 0), 0.0625)
        kl = edt.topk_kl({"a": -0.1, "b": -3.0}, {"a": -3.0, "b": -0.1})
        self.assertTrue(math.isfinite(kl))
        self.assertGreater(kl, 1.0)

    def test_strict_json_bool_does_not_equal_int(self):
        self.assertFalse(edt.strict_json_equal(True, 1))
        self.assertFalse(edt.strict_json_equal(False, 0))
        self.assertFalse(edt.strict_json_equal({"active": True}, {"active": 1}))
        self.assertFalse(edt.strict_json_equal([True], [1]))
        self.assertTrue(edt.strict_json_equal(True, True))
        self.assertTrue(edt.strict_json_equal(1, 1.0))

        expected = {"name": "tensor-node", "count": 17, "price": 42.5, "active": True}
        ok, detail = edt.check_exact_or_json('{"name":"tensor-node","count":17,"price":42.5,"active":1}', "json_exact", expected)
        self.assertFalse(ok, detail)

        call = {
            "function": {
                "name": "get_weather",
                "arguments": '{"location":"Berlin","units":"celsius","include_hourly":1,"details":{"day":"2026-03-14","precision":1}}',
            }
        }
        scenario = next(x for x in edt.TOOL_SCENARIOS if x["id"] == "tool.weather.hourly_nested")
        errors, _parsed = edt.validate_tool_calls([call], scenario["expected_calls"])
        self.assertTrue(any("argument mismatch" in err for err in errors), errors)

    def test_strict_json_rejects_duplicate_keys_and_nonfinite_values(self):
        expected = {"a": 1}
        ok, detail = edt.check_exact_or_json('{"a":0,"a":1}', "json_exact", expected)
        self.assertFalse(ok, detail)
        self.assertIn("duplicate", detail)
        ok, detail = edt.check_exact_or_json('{"a":NaN}', "json_exact", {"a": 1})
        self.assertFalse(ok, detail)
        self.assertIn("strict JSON", detail)
        ok, detail = edt.check_exact_or_json('{"a":1e999}', "json_exact", {"a": 1})
        self.assertFalse(ok, detail)
        self.assertIn("non-finite", detail)

    def test_json_exact_ordered_checks_key_order(self):
        expected = {"job": "kernel", "passed": 19, "failed": 1}
        ok, _detail = edt.check_exact_or_json('{"job":"kernel","passed":19,"failed":1}', "json_exact_ordered", expected)
        self.assertTrue(ok)
        ok, detail = edt.check_exact_or_json('{"passed":19,"job":"kernel","failed":1}', "json_exact_ordered", expected)
        self.assertFalse(ok, detail)
        self.assertIn("key order", detail)

    def test_topk_kl_boundary_churn_does_not_false_fail(self):
        def logs(probs):
            return {token: math.log(prob) for token, prob in probs.items()}

        base = logs({"a": 0.70, "b": 0.15, "c": 0.08, "d": 0.06, "e": 0.005})
        cand = logs({"a": 0.70, "b": 0.15, "c": 0.08, "d": 0.06, "f": 0.005})
        detail = edt.topk_kl_detail(base, cand)
        self.assertIsNotNone(detail)
        self.assertLess(detail["kl"], 0.01)
        self.assertAlmostEqual(detail["baseline_tail_mass"], 0.005, places=12)
        self.assertAlmostEqual(detail["candidate_tail_mass"], 0.005, places=12)
        self.assertAlmostEqual(detail["baseline_only_captured_mass"], 0.005, places=12)
        self.assertAlmostEqual(detail["candidate_only_captured_mass"], 0.005, places=12)
        self.assertGreater(detail["total_variation"], 0.0)

    def test_compare_runs_refuses_unpaired_seed_or_battery(self):
        def doc(seed, battery):
            return {
                "schema_version": edt.SCHEMA_VERSION,
                "seed": seed,
                "sampling_mode": "greedy",
                "sampling_params": edt.SAMPLING_MODES["greedy"],
                "battery_sha256": battery,
                "repetition_count": 1,
                "items": [],
            }

        battery = edt.battery_sha256()
        edt.compare_runs(doc(4242, battery), doc(4242, battery))
        with self.assertRaisesRegex(ValueError, "seed"):
            edt.compare_runs(doc(4242, battery), doc(4243, battery))
        with self.assertRaisesRegex(ValueError, "battery_sha256"):
            edt.compare_runs(doc(4242, battery), doc(4242, "0" * 64))

    def test_sandbox_rejects_dunder_escape_and_word_needles_are_boundaried(self):
        ok, errors = edt.safe_execute_python("def f():\n    return ().__class__.__base__.__subclasses__()\n", "f", [])
        self.assertFalse(ok)
        self.assertTrue(any("dunder" in err or "private" in err for err in errors), errors)
        self.assertTrue(edt.contains_word_needle("Carrier IB flight 3164", "ib"))
        self.assertFalse(edt.contains_word_needle("This is possible", "ib"))

    def test_sandbox_wallclock_timeout_does_not_hang_harness(self):
        started = time.monotonic()
        ok, errors = edt.safe_execute_python(
            "def f():\n    while True:\n        pass\n",
            "f",
            [{"args": [], "expected": None}],
            timeout_s=0.2,
        )
        elapsed = time.monotonic() - started
        self.assertFalse(ok)
        self.assertTrue(any("timeout" in err for err in errors), errors)
        self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
