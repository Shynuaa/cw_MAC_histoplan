import copy
import json
import time
from dataclasses import dataclass, field
from agents import ModelError
from tools import merge_brief, missing_brief, inspect_manifest, check_plan, validate_manifest, digest, InputError


def plan_markdown(plan, brief, status, review, audit):
    if not plan:
        return ""
    lines = ["# План эксперимента HistoPlan", "", "**Статус:** " + status,
             "**Датасет:** " + brief.get("dataset", ""), "**Оборудование:** " + brief.get("hardware", ""),
             "**Бюджет:** %s ч; **seed:** %s" % (brief.get("time_budget_hours"), brief.get("seed")), "",
             "## Цель", str(plan.get("objective", "")), "", "## Baseline"]
    for field in ("baseline", "split", "metrics", "protocol"):
        if field != "baseline":
            lines += ["", "## " + {"split": "Разделение", "metrics": "Метрики", "protocol": "Протокол"}[field]]
        values = plan.get(field, {})
        if not isinstance(values, dict):
            values = {"ошибка структуры": str(values)}
        for k, v in values.items():
            lines.append("- **%s:** %s" % (k, ", ".join(map(str, v)) if isinstance(v, list) else v))
    for key, title in (("steps", "Порядок работы"), ("reproducibility", "Что сохранить"), ("limitations", "Ограничения")):
        lines += ["", "## " + title]
        values = plan.get(key, [])
        if not isinstance(values, list):
            values = ["Некорректный формат раздела; требуется доработка."]
        lines += ["%s. %s" % (i, text) for i, text in enumerate(values, 1)]
    lines += ["", "## Рецензия", review.get("message", "")]
    lines += ["- " + x for x in review.get("changes", [])]
    lines += ["", "## Аудит данных", "Статус: " + audit["status"]]
    lines += ["- " + x for x in audit["blockers"]]
    lines += ["", "Это предложенный протокол, а не результаты выполненного обучения."]
    return "\n".join(lines) + "\n"


@dataclass
class Session:
    provider: object
    brief: dict = field(default_factory=dict)
    manifest: object = None
    last_plan: object = None
    last_review: object = None
    events: list = field(default_factory=list)
    turns: int = 0
    _last_signature: str = None
    _last_cached_result: object = None

    def emit(self, sender, recipient, kind, payload):
        self.events.append({"seq": len(self.events) + 1, "turn": self.turns, "from": sender,
                            "to": recipient, "kind": kind, "payload": copy.deepcopy(payload)})

    def call(self, role, context):
        before = len(self.provider.calls)
        attempts_before = len(getattr(self.provider, "attempts", []))
        try:
            answer = self.provider.respond(role, context)
        except ModelError as exc:
            self.emit("llm", role, "model_error", {"kind": exc.kind, "message": str(exc), "requested_model": self.provider.model,
                      "api_attempted": len(getattr(self.provider, "attempts", [])) > attempts_before,
                      "diagnostics": exc.details})
            raise
        if not isinstance(answer, dict):
            raise ModelError("Агент вернул ответ неверного типа.")
        for item in self.provider.calls[before:]:
            self.emit("llm", role, "model_response", item)
        return answer

    def state(self):
        return {"brief": copy.deepcopy(self.brief), "turns": self.turns, "has_manifest": self.manifest is not None,
                "has_plan": self.last_plan is not None, "last_decision": (self.last_review or {}).get("decision")}

    def usage(self):
        if not hasattr(self.provider, "usage_status"):
            return None
        try:
            return self.provider.usage_status()
        except ModelError as exc:
            return {"error": str(exc), "unavailable": True}

    def finish(self, result, started, attempts_before, cache_hit=False):
        result.update({"usage": self.usage(), "cache_hit": cache_hit,
                       "performance": {"elapsed_seconds": round(time.monotonic()-started, 3),
                                       "network_calls": len(getattr(self.provider, "attempts", []))-attempts_before}})
        return result

    def review(self, plan, audit):
        self.emit("reviewer", "tool", "check_plan", {"brief": self.brief, "plan": plan})
        issues = check_plan(plan, self.brief)
        self.emit("tool", "reviewer", "plan_check", {"issues": issues})
        review = self.call("reviewer", {"brief": self.brief, "plan": plan,
                           "manifest_audit": audit, "plan_issues": issues})
        if review.get("decision") not in ("accept", "revise", "ask_data") or not isinstance(review.get("message"), str):
            raise ModelError("Рецензент вернул неверное решение.")
        changes = review.get("changes")
        if not isinstance(changes, list) or len(changes) > 100 or any(not isinstance(x, str) or len(x) > 4000 for x in changes):
            raise ModelError("Рецензент вернул неверный список замечаний.")
        # Явно фиксируем защиту от необоснованного accept; исходная реплика модели остаётся в журнале.
        safe = "revise" if issues else "ask_data" if audit["blockers"] else None
        if safe and review["decision"] != safe:
            self.emit("orchestrator", "reviewer", "guard", {"raw_decision": review["decision"], "effective_decision": safe})
            review = dict(review, decision=safe, changes=issues or audit["blockers"],
                          message=review["message"] + " Обязательные проверки требуют дополнительного действия.")
        self.emit("reviewer", "planner", "review", review)
        return review, issues

    def turn(self, request, brief_update, manifest=None, replace_manifest=False):
        started = time.monotonic()
        attempts_before = len(getattr(self.provider, "attempts", []))
        if not isinstance(request, str) or not request.strip() or len(request) > 4000:
            raise InputError("Введите запрос длиной от 1 до 4000 символов.")
        brief = merge_brief(self.brief, brief_update)
        new_manifest = validate_manifest(manifest) if manifest is not None else None
        self.turns += 1
        previous = self.state()
        previous_plan = copy.deepcopy(self.last_plan)
        previous_review = copy.deepcopy(self.last_review)
        remembered = sorted(k for k in self.brief if k not in brief_update)
        self.brief = brief
        if replace_manifest:
            self.manifest = new_manifest
        elif new_manifest is not None:
            self.manifest = new_manifest
        self.emit("user", "planner", "request", {"text": request, "brief_update": brief_update,
                  "memory_before": previous, "remembered_fields": remembered,
                  "manifest_updated": replace_manifest or new_manifest is not None})
        signature = digest({"request": request.strip(), "brief": self.brief, "manifest": self.manifest,
                            "model": self.provider.model, "mode": self.provider.mode,
                            "review_mode": getattr(self.provider, "review_mode", "rules")})
        if signature == self._last_signature and self._last_cached_result is not None:
            result = copy.deepcopy(self._last_cached_result)
            result["memory"] = self.state()
            self.emit("orchestrator", "user", "cache_hit", {"message": "Повторный результат получен из памяти без нового обращения к LLM."})
            result = self.finish(result, started, attempts_before, True)
            self.emit("orchestrator", "user", "result", result)
            return result
        self.last_plan, self.last_review = None, None
        self._last_signature, self._last_cached_result = None, None
        if hasattr(self.provider, "begin_turn"):
            self.provider.begin_turn()
        context = {"request": request, "brief": self.brief, "required_missing": missing_brief(self.brief),
                   "previous_plan": previous_plan,
                   "feedback": previous_review if previous_review and previous_review.get("decision") != "accept" else None}
        self.emit("planner", "tool", "inspect_manifest", {"classes": self.brief.get("classes", [])})
        audit = inspect_manifest(self.manifest, self.brief.get("classes", []))
        self.emit("tool", "planner", "manifest_audit", audit)
        context["manifest_audit"] = audit
        proposal = ({"action": "ask", "question": "Заполните условия: " + "; ".join(context["required_missing"]) + "."}
                    if context["required_missing"] else self.call("planner", context))
        if proposal.get("action") == "ask" or context["required_missing"]:
            question = proposal.get("question") if proposal.get("action") == "ask" else None
            if not isinstance(question, str) or not question.strip():
                question = "Заполните условия: " + "; ".join(context["required_missing"]) + "."
            self.emit("planner", "user", "question", {"text": question})
            return self.finish({"status": "need_brief", "text": question, "plan": None, "review": None,
                                "audit": audit, "memory": self.state(), "mode": self.provider.mode, "markdown": ""},
                               started, attempts_before)
        if proposal.get("action") != "propose" or not isinstance(proposal.get("plan"), dict):
            raise ModelError("Планировщик должен вернуть propose с объектом plan либо ask с вопросом.")
        plan = proposal["plan"]
        self.emit("planner", "reviewer", "proposal", {"plan": plan, "revision": 0})
        review, issues = self.review(plan, audit)
        if review["decision"] == "revise" and getattr(self.provider, "max_planner_calls_per_turn", 2) > 1:
            context.update({"feedback": review, "previous_plan": plan})
            revised = self.call("planner", context)
            if revised.get("action") != "propose" or not isinstance(revised.get("plan"), dict):
                raise ModelError("После рецензии не получен исправленный план.")
            plan = revised["plan"]
            self.emit("planner", "reviewer", "proposal", {"plan": plan, "revision": 1})
            review, issues = self.review(plan, audit)
        status = {"accept": "reviewed", "revise": "needs_revision", "ask_data": "needs_data"}[review["decision"]]
        self.last_plan, self.last_review = copy.deepcopy(plan), copy.deepcopy(review)
        text = {"reviewed": "План согласован по представленным условиям. Следующий шаг — пилотный замер.",
                "needs_revision": "План требует доработки; замечания показаны ниже.",
                "needs_data": "Предварительный план подготовлен. До запуска нужно дополнить или исправить реестр."}[status]
        result = {"status": status, "text": text, "plan": plan, "review": review, "audit": audit,
                  "memory": self.state(), "mode": self.provider.mode,
                  "markdown": plan_markdown(plan, self.brief, status, review, audit)}
        result = self.finish(result, started, attempts_before)
        if status != "needs_revision":
            self._last_signature, self._last_cached_result = signature, copy.deepcopy(result)
        self.emit("orchestrator", "user", "result", result)
        return result

    def export(self):
        return {"mode": self.provider.mode, "configured_model": self.provider.model,
                "review_mode": getattr(self.provider, "review_mode", "rules"), "usage": self.usage(),
                "memory": self.state(), "manifest": copy.deepcopy(self.manifest), "events": copy.deepcopy(self.events)}

