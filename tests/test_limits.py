"""Проверки экономного режима без реальных запросов к OpenRouter."""
import copy
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest.mock import patch
from agents import ROOT, OpenRouter, UsageLedger, ModelError, compact_context, example_plan
from workflow import Session


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "usage.sqlite3"
        self.ledger = UsageLedger(self.path, limit=30)
        self.key = "unit-test-" + self._testMethodName
        self.brief = json.loads((ROOT / "data/initial.json").read_text(encoding="utf-8"))["brief"]
        self.manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
        self.provider = OpenRouter(self.key, "unit-model", ledger=self.ledger, review_mode="rules")

    def tearDown(self):
        self.folder.cleanup()

    def response(self):
        return {"action": "propose", "plan": example_plan(self.brief)}, "returned-test-model", "test-request-id"

    def test_limit_persists_and_initial_used_cannot_lower_counter(self):
        self.ledger.set_used_floor("key", 7)
        self.ledger.set_used_floor("key", 2)
        self.ledger.reserve("key")
        another = UsageLedger(self.path, limit=30)
        self.assertEqual(another.status("key")["used"], 8)
        self.assertEqual(another.status("other-key")["used"], 0)

    def test_limit_blocks_before_network(self):
        self.provider.ledger = UsageLedger(self.path, limit=0)
        with patch.object(self.provider, "_request") as network:
            with self.assertRaises(ModelError) as error:
                self.provider.respond("planner", {"brief": self.brief})
        self.assertEqual(error.exception.kind, "daily_limit")
        network.assert_not_called()

    def test_counter_rolls_over_on_utc_day(self):
        day = ["2026-12-28"]
        ledger = UsageLedger(self.path, limit=1, day_fn=lambda: day[0])
        ledger.reserve("key")
        with self.assertRaises(ModelError): ledger.reserve("key")
        day[0] = "2026-12-29"
        self.assertEqual(ledger.status("key")["used"], 0)
        ledger.reserve("key")

    def test_concurrent_reservations_cannot_exceed_limit(self):
        ledger = UsageLedger(self.path, limit=3)
        ledger.status("key")
        results, lock = [], threading.Lock()
        def attempt():
            try:
                ledger.reserve("key")
                ok = True
            except ModelError:
                ok = False
            with lock: results.append(ok)
        threads = [threading.Thread(target=attempt) for _ in range(8)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertEqual(sum(results), 3)
        self.assertEqual(ledger.status("key")["used"], 3)

    def test_live_action_uses_one_request_and_repeat_is_cached(self):
        session = Session(self.provider)
        with patch.object(self.provider, "_request", return_value=self.response()) as network:
            first = session.turn("Составь план.", self.brief, self.manifest, True)
            second = session.turn("Составь план.", {}, self.manifest, True)
        self.assertEqual(first["status"], "reviewed")
        self.assertEqual(first["review"]["source"], "rules")
        self.assertEqual(first["performance"]["network_calls"], 1)
        self.assertTrue(second["cache_hit"])
        self.assertEqual(second["performance"]["network_calls"], 0)
        self.assertEqual(second["usage"]["used"], 1)
        self.assertEqual(network.call_count, 1)
        self.assertEqual(second["memory"]["turns"], 2)
        self.assertEqual([x["role"] for x in self.provider.calls], ["planner"])
        self.assertEqual(len([e for e in session.events if e["kind"] == "model_response"]), 1)

    def test_missing_conditions_cost_zero_requests(self):
        with patch.object(self.provider, "_request") as network:
            result = Session(self.provider).turn("Составь план.", {})
        self.assertEqual(result["status"], "need_brief")
        self.assertEqual(result["usage"]["used"], 0)
        network.assert_not_called()

    def test_revision_requires_next_action_not_hidden_requests(self):
        bad = example_plan(self.brief)
        bad["split"]["unit"] = "image"
        feedback = []
        def respond(request, timeout):
            context = json.loads(json.loads(request.data)["messages"][1]["content"])
            feedback.append(context.get("feedback"))
            plan = bad if len(feedback) == 1 else example_plan(self.brief)
            return {"action": "propose", "plan": plan}, "test-model", "test-id"
        session = Session(self.provider)
        with patch.object(self.provider, "_request", side_effect=respond) as network:
            first = session.turn("Составь план.", self.brief, self.manifest)
            self.assertEqual(network.call_count, 1)
            second = session.turn("Исправь замечания рецензента.", {})
        self.assertEqual(first["status"], "needs_revision")
        self.assertEqual(second["status"], "reviewed")
        self.assertEqual(feedback[1]["decision"], "revise")
        self.assertEqual(network.call_count, 2)

    def test_timeout_returns_without_waiting_for_stuck_response(self):
        release, done = threading.Event(), threading.Event()
        def stuck(*args):
            release.wait(1)
            done.set()
            return self.response()
        self.provider.timeout = .025
        self.provider.begin_turn()
        try:
            with patch.object(self.provider, "_request", side_effect=stuck) as network:
                start = time.monotonic()
                with self.assertRaises(ModelError) as error:
                    self.provider.respond("planner", {"brief": self.brief})
                self.assertEqual(error.exception.kind, "timeout")
                self.assertLess(time.monotonic()-start, .4)
                self.provider.begin_turn()
                with self.assertRaises(ModelError) as second:
                    self.provider.respond("planner", {"brief": self.brief})
                self.assertEqual(second.exception.kind, "inflight")
                self.assertEqual(network.call_count, 1)
                self.assertEqual(self.ledger.status(self.provider.key_id)["used"], 1)
        finally:
            release.set()
            done.wait(1)

    def test_403_reason_is_shown_and_even_new_session_cannot_repeat(self):
        message = "Provider denied by account policy. " + self.key
        http = urllib.error.HTTPError("https://openrouter.ai/api/v1/chat/completions", 403, "Forbidden", {},
              io.BytesIO(json.dumps({"error": {"message": message}}).encode("utf-8")))
        opener = type("Opener", (), {"open": lambda *args, **kwargs: (_ for _ in ()).throw(http)})()
        with patch("agents.urllib.request.build_opener", return_value=opener) as network:
            with self.assertRaises(ModelError) as first: self.provider.respond("planner", {})
            self.assertEqual(first.exception.kind, "http_403")
            self.assertIn("Provider denied by account policy", str(first.exception))
            self.assertNotIn(self.key, str(first.exception))
            another = OpenRouter(self.key, "unit-model", ledger=self.ledger)
            with self.assertRaises(ModelError) as second: another.respond("planner", {})
            self.assertEqual(second.exception.kind, "access_blocked")
            self.assertEqual(network.call_count, 1)
        self.assertEqual(self.ledger.status(self.provider.key_id)["used"], 1)

    def test_403_includes_json_and_plain_text_reason(self):
        data = {"error": {"message": "Provider returned error", "metadata": {
                "raw": json.dumps({"error": {"message": "Policy denied access"}})}}}
        http = urllib.error.HTTPError("https://openrouter.ai/api/v1/chat/completions", 403,
                   "Forbidden", {}, io.BytesIO(json.dumps(data).encode("utf-8")))
        error = self.provider.http_error(http)
        self.assertIn("Policy denied access", str(error))
        for raw in [b"Access denied by network gateway", b"<html><body>Access denied by network gateway</body></html>"]:
            with self.subTest(raw=raw):
                plain = urllib.error.HTTPError("https://openrouter.ai/api/v1/chat/completions", 403,
                             "Forbidden", {}, io.BytesIO(raw))
                self.assertIn("Access denied by network gateway", str(self.provider.http_error(plain)))

    def test_429_cooldown_does_not_send_repeat(self):
        http = urllib.error.HTTPError("https://openrouter.ai/api/v1/chat/completions", 429, "Too many requests",
                 {"Retry-After": "60"}, io.BytesIO(b'{"error":{"message":"Daily quota reached"}}'))
        opener = type("Opener", (), {"open": lambda *args, **kwargs: (_ for _ in ()).throw(http)})()
        with patch("agents.urllib.request.build_opener", return_value=opener) as network:
            with self.assertRaises(ModelError): self.provider.respond("planner", {})
            self.provider.begin_turn()
            with self.assertRaises(ModelError) as error: self.provider.respond("planner", {})
            self.assertEqual(error.exception.kind, "access_blocked")
            self.assertEqual(network.call_count, 1)

    def test_counter_does_not_store_api_key(self):
        self.ledger.reserve(self.provider.key_id)
        self.assertNotIn(self.key.encode("utf-8"), self.path.read_bytes())

    def test_full_review_is_explicit_and_bounded(self):
        provider = OpenRouter(self.key, "unit-model", ledger=self.ledger, review_mode="llm")
        reply = ({"decision":"accept","message":"OK","changes":[]}, "test", "id")
        with patch.object(provider, "_request", return_value=reply) as network:
            provider.respond("planner", {})
            provider.respond("reviewer", {})
            with self.assertRaises(ModelError) as error: provider.respond("planner", {})
        self.assertEqual(error.exception.kind, "action_limit")
        self.assertEqual(network.call_count, 2)

    def test_context_is_compact_without_mutating_full_audit(self):
        source = {"brief": self.brief, "manifest_audit": {"blockers": ["x"*800]*20,
                  "missing": ["patient_id"]*20, "overlaps": []}, "previous_plan": example_plan(self.brief)}
        original = copy.deepcopy(source)
        result = compact_context(source)
        self.assertEqual(source, original)
        self.assertEqual(result["manifest_audit"]["blockers_total"], 20)
        self.assertEqual(len(result["manifest_audit"]["blockers"]), 6)
        self.assertNotIn("steps", result["previous_plan"])


if __name__ == "__main__":
    unittest.main()
