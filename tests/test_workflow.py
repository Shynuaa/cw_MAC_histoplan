import copy
import io
import tempfile
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import demo
import json
import unittest
from unittest.mock import patch
from agents import ROOT, DemoProvider, OpenRouter, ModelError, example_plan, UsageLedger
from workflow import Session
from tools import InputError, load_manifest, validate_manifest, merge_brief, inspect_manifest, check_plan


@contextmanager
def cp1251_file_defaults():
    """Воспроизводит системную текстовую кодировку, вызвавшую ошибку у пользователя."""
    original_open = Path.open

    def system_open(path, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
        if "b" not in mode and encoding in (None, "locale"):
            encoding = "cp1251"
        return original_open(path, mode=mode, buffering=buffering, encoding=encoding,
                             errors=errors, newline=newline)

    with patch.object(Path, "open", system_open):
        yield


class HistoPlanTests(unittest.TestCase):
    def setUp(self):
        self.initial = json.loads((ROOT / "data/initial.json").read_text(encoding="utf-8"))
        self.continued = json.loads((ROOT / "data/continued.json").read_text(encoding="utf-8"))
        self.brief = self.initial["brief"]
        self.manifest = self.continued["manifest"]

    def audit(self, manifest=None):
        return inspect_manifest(self.manifest if manifest is None else manifest, self.brief["classes"])

    def test_complete_disjoint_registry(self):
        a = self.audit()
        self.assertEqual(a["status"], "disjoint")
        self.assertEqual((a["records"], a["patients"]), (8, 8))
        self.assertEqual(a["class_counts"]["test"], {"benign": 1, "tumor": 1})

    def test_all_three_cross_split_pairs(self):
        m = copy.deepcopy(self.manifest)
        m["records"][4]["patient_id"] = "P01"
        m["records"][6]["patient_id"] = "P01"
        a = self.audit(m)
        self.assertEqual(a["status"], "leakage")
        self.assertEqual({tuple(x["splits"]) for x in a["overlaps"]},
                         {("train", "validation"), ("train", "test"), ("validation", "test")})

    def test_cross_site_patient_overlap_has_row_evidence(self):
        m = copy.deepcopy(self.manifest)
        m["records"][6]["patient_id"] = "P01"
        m["records"][6]["site"] = "other_hospital"
        x = self.audit(m)["overlaps"][0]
        self.assertEqual((x["train"][0]["row"], x["test"][0]["row"]), (1, 7))

    def test_partial_registry_cannot_be_approved(self):
        a = self.audit(self.initial["manifest"])
        self.assertEqual(a["status"], "incomplete")
        self.assertIn("полный список test", ";".join(a["blockers"]))

    def test_global_identity_must_be_confirmed(self):
        m = copy.deepcopy(self.manifest)
        m["global_patient_ids"] = False
        self.assertEqual(self.audit(m)["status"], "incomplete")

    def test_repeat_patient_inside_split_is_allowed(self):
        m = copy.deepcopy(self.manifest)
        m["records"][1]["patient_id"] = "P01"
        self.assertEqual(self.audit(m)["status"], "disjoint")

    def test_duplicate_sample_is_detected(self):
        m = copy.deepcopy(self.manifest)
        m["records"][1]["sample_id"] = "img_01"
        self.assertTrue(any("Повтор sample_id" in x for x in self.audit(m)["blockers"]))

    def test_missing_patient_and_unknown_label(self):
        m = copy.deepcopy(self.manifest)
        m["records"][0]["patient_id"] = ""
        m["records"][0]["label"] = "unknown"
        a = self.audit(m)
        self.assertEqual(a["status"], "incomplete")
        self.assertEqual(len(a["missing"]), 2)

    def test_empty_split_is_not_usable_for_classification(self):
        m = copy.deepcopy(self.manifest)
        m["records"] = [r for r in m["records"] if r["split"] != "test"]
        self.assertEqual(self.audit(m)["status"], "incomplete")

    def test_manifest_not_provided(self):
        self.assertEqual(inspect_manifest(None, ["benign", "tumor"])["status"], "not_provided")

    def test_csv_confirmation_is_explicit(self):
        text = (ROOT / "data/manifest.csv").read_text(encoding="utf-8")
        self.assertEqual(self.audit(load_manifest(text, "csv"))["status"], "incomplete")
        self.assertEqual(self.audit(load_manifest(text, "csv", True, True))["status"], "disjoint")

    def test_invalid_manifest_is_rejected(self):
        for obj in ({}, [], {"records": [{"sample_id": "x", "split": "invalid"}]}):
            with self.assertRaises(InputError):
                validate_manifest(obj)

    def test_invalid_conditions_are_rejected(self):
        for update in ({"time_budget_hours": -1}, {"time_budget_hours": True}, {"time_budget_hours": float("nan")},
                       {"classes": ["tumor", "tumor"]}, {"seed": True}, {"hardware": "TPU"}, {"other": 1}):
            with self.assertRaises(InputError):
                merge_brief({}, update)

    def test_correct_protocol_passes_checks(self):
        self.assertEqual(check_plan(example_plan(self.brief), self.brief), [])

    def test_image_split_and_accuracy_are_rejected(self):
        p = example_plan(self.brief)
        p["split"]["unit"], p["metrics"]["primary"] = "image", "accuracy"
        issues = check_plan(p, self.brief)
        self.assertEqual(len(issues), 2)

    def test_test_set_must_not_select_model_or_fit_preprocessing(self):
        p = example_plan(self.brief)
        p["protocol"]["model_selection"] = "test"
        p["protocol"]["preprocessing_fit"] = "all"
        self.assertEqual(len(check_plan(p, self.brief)), 2)

    def test_pilot_cannot_exceed_budget_and_seed_must_match(self):
        p = example_plan(self.brief)
        p["protocol"]["pilot_minutes"], p["protocol"]["seed"] = 121, 99
        self.assertEqual(len(check_plan(p, self.brief)), 2)

    def test_reviewer_feedback_changes_proposal(self):
        s = Session(DemoProvider())
        r = s.turn(self.initial["request"], self.brief, self.initial["manifest"], True)
        proposals = [e["payload"]["plan"] for e in s.events if e["kind"] == "proposal"]
        self.assertEqual(proposals[0]["split"]["unit"], "image")
        self.assertEqual(proposals[1]["split"]["unit"], "patient")
        self.assertEqual(proposals[1]["metrics"]["primary"], "macro_f1")
        self.assertEqual(r["status"], "needs_data")

    def test_continuation_remembers_cpu_and_two_hours(self):
        s = Session(DemoProvider())
        s.turn(self.initial["request"], self.brief, self.initial["manifest"], True)
        r = s.turn(self.continued["request"], {}, self.manifest, True)
        self.assertEqual(r["status"], "reviewed")
        self.assertEqual(r["memory"]["brief"]["hardware"], "cpu")
        self.assertEqual(r["memory"]["brief"]["time_budget_hours"], 2)
        event = [e for e in s.events if e["kind"] == "request"][-1]
        self.assertIn("hardware", event["payload"]["remembered_fields"])
        self.assertIn("time_budget_hours", event["payload"]["remembered_fields"])

    def test_missing_brief_asks_instead_of_inventing(self):
        r = Session(DemoProvider()).turn("Составь план.", {})
        self.assertEqual(r["status"], "need_brief")
        self.assertIsNone(r["plan"])

    def test_no_manifest_yields_only_preliminary_plan(self):
        r = Session(DemoProvider()).turn("Составь план.", self.brief)
        self.assertEqual(r["status"], "needs_data")

    def test_separate_sessions_do_not_share_conditions(self):
        a, b = Session(DemoProvider()), Session(DemoProvider())
        a.turn("План.", self.brief, self.manifest)
        self.assertEqual(b.brief, {})

    def test_condition_update_preserves_other_facts(self):
        s = Session(DemoProvider())
        s.turn("План.", self.brief, self.manifest)
        r = s.turn("Теперь GPU, бюджет прежний.", {"hardware": "gpu"})
        self.assertEqual(r["memory"]["brief"]["time_budget_hours"], 2)
        self.assertEqual(r["plan"]["baseline"]["model"], "mobilenet_v3_small")

    def test_unjustified_model_accept_is_not_trusted(self):
        class WrongReviewer(DemoProvider):
            def respond(self, role, ctx):
                if role == "reviewer":
                    return {"decision": "accept", "message": "Всё хорошо.", "changes": []}
                return super().respond(role, ctx)
        s = Session(WrongReviewer())
        r = s.turn("План.", self.brief, self.initial["manifest"])
        self.assertEqual(r["status"], "needs_data")
        self.assertTrue(any(e["kind"] == "guard" for e in s.events))

    def test_revision_loop_is_bounded(self):
        class NeverAgrees(DemoProvider):
            def respond(self, role, ctx):
                if role == "reviewer":
                    return {"decision": "revise", "message": "Уточнить обоснование.", "changes": ["Уточнить обоснование."]}
                return super().respond(role, ctx)
        s = Session(NeverAgrees())
        r = s.turn("План.", self.brief, self.manifest)
        self.assertEqual(r["status"], "needs_revision")
        self.assertEqual(len([e for e in s.events if e["kind"] == "proposal"]), 2)

    def test_future_turn_does_not_mutate_saved_events(self):
        s = Session(DemoProvider())
        s.turn("План.", self.brief, self.initial["manifest"])
        old = copy.deepcopy(s.events)
        s.turn("Продолжи.", {}, self.manifest)
        self.assertEqual(s.events[:len(old)], old)

    def test_clearing_manifest_invalidates_previous_agreement(self):
        s = Session(DemoProvider())
        s.turn("План.", self.brief, self.manifest)
        r = s.turn("Проверь без реестра.", {}, None, True)
        self.assertEqual(r["status"], "needs_data")

    def test_failed_model_call_clears_previous_result(self):
        class Fails(DemoProvider):
            fail = False
            def respond(self, role, ctx):
                if self.fail:
                    raise ModelError("Тестовый сбой.")
                return super().respond(role, ctx)
        provider = Fails()
        s = Session(provider)
        s.turn("План.", self.brief, self.manifest)
        provider.fail = True
        with self.assertRaises(ModelError):
            s.turn("Обнови.", {"hardware": "gpu"})
        self.assertIsNone(s.last_review)
        self.assertIsNone(s.last_plan)

    def test_prompts_are_utf8_with_cp1251_default(self):
        with cp1251_file_defaults():
            with self.assertRaises(UnicodeDecodeError):
                (ROOT / "prompts/planner.txt").read_text()
            for role in ("planner", "reviewer"):
                prompt = (ROOT / "prompts" / (role + ".txt")).read_text(encoding="utf-8")
                self.assertIn("HistoPlan", prompt)
                self.assertIn("Ты", prompt)
        # Вызов продакшен-кода и сетевой контракт с такой же кодировкой проверены ниже.

    def test_demo_saves_utf8_with_cp1251_default(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            for name in ("initial.json", "continued.json"):
                (root / "data" / name).write_bytes((ROOT / "data" / name).read_bytes())
            with cp1251_file_defaults(), patch.object(demo, "ROOT", root), redirect_stdout(io.StringIO()):
                demo.run()
            out = root / "examples/demo"
            session = json.loads((out / "session.json").read_bytes().decode("utf-8"))
            self.assertEqual(session["memory"]["turns"], 2)
            self.assertIn("ОБРАЩЕНИЕ 2", (out / "transcript.txt").read_bytes().decode("utf-8"))
            self.assertIn("224×224", (out / "plan.md").read_bytes().decode("utf-8"))

    def test_api_contract_without_network(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self, n):
                return json.dumps({"id": "test-only", "model": "actual-model", "choices": [
                    {"message": {"content": '{"action":"ask","question":"Какой датасет?"}'}}]}).encode()
        class Opener:
            def open(self, request, timeout):
                self.request = request
                return Response()
        opener = Opener()
        with tempfile.TemporaryDirectory() as folder, cp1251_file_defaults(), patch("agents.urllib.request.build_opener", return_value=opener):
            provider = OpenRouter("test-key", "chosen-model", ledger=UsageLedger(Path(folder) / "usage.sqlite3"))
            answer = provider.respond("planner", {"brief": {}})
        self.assertEqual(answer["action"], "ask")
        self.assertEqual(provider.calls[0]["returned_model"], "actual-model")
        self.assertNotIn("test-key", json.dumps(provider.calls))
        self.assertEqual(json.loads(opener.request.data)["model"], "chosen-model")
        self.assertIn("Планировщик", json.loads(opener.request.data)["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()

