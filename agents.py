"""LLM-планировщик, экономный рецензент и локальный учёт запросов."""
import copy
import hashlib
import html
import json
import math
import os
import platform
import queue
import re
import sqlite3
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
_ACCESS_LOCK = threading.Lock()
_DENIED = {}
_INFLIGHT = set()


class ModelError(RuntimeError):
    def __init__(self, message, kind="model", details=None):
        super().__init__(message)
        self.kind = kind
        self.details = details or {}


def final_content(text):
    """Discard optional reasoning blocks; never inspect provider reasoning fields."""
    text = text.lstrip("\ufeff \t\r\n")
    while re.match(r"<think\b", text, re.I):
        if ">" not in text:
            return ""
        text = re.sub(r"^<think\b[^>]*>.*?(?:</think\s*>|$)", "", text,
                      count=1, flags=re.I | re.S).lstrip("\ufeff \t\r\n")
    return text


def decode_model_json(text):
    """Unwrap complete objects locally. Never guess missing syntax or values."""
    text = final_content(text).strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    if fence:
        text = fence.group(1).strip()

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Повторяющийся ключ JSON: " + key)
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("Недопустимая константа JSON: " + value)

    decoder = json.JSONDecoder(object_pairs_hook=unique, parse_constant=invalid_constant)
    # Only the first opening delimiter is eligible: a broken outer object
    # must not be mistaken for a valid nested plan.
    if text.startswith('"'):
        unwrapped = decoder.decode(text)
        if not isinstance(unwrapped, str):
            raise ValueError("Ожидался JSON-объект")
        text = unwrapped.strip()
    opening = re.search(r"[\{\[]", text)
    if opening is None:
        raise ValueError("JSON-объект отсутствует")
    prefix = text[:opening.start()]
    if any(c in prefix for c in '}]")'):
        raise ValueError("Неоднозначная обёртка JSON")
    value, end = decoder.raw_decode(text, opening.start())
    tail = text[end:]
    if any(c in tail for c in '{}[]'):
        raise ValueError("Несколько объектов или лишние скобки в ответе")
    if not isinstance(value, dict):
        raise ValueError("Ожидался JSON-объект")
    return value


def setting(name, default, low, high, integer=False):
    try:
        value = int(os.environ.get(name, default)) if integer else float(os.environ.get(name, default))
    except (TypeError, ValueError):
        raise ModelError("Проверьте настройку %s." % name, "config") from None
    if not math.isfinite(value) or not low <= value <= high:
        raise ModelError("Настройка %s должна быть от %s до %s." % (name, low, high), "config")
    return value


def tls_context():
    """Keep CA/hostname validation; compatibility matches pre-3.13 strictness."""
    mode = os.environ.get("HISTOPLAN_TLS_COMPAT", "0")
    if mode not in ("0", "1"):
        raise ModelError("HISTOPLAN_TLS_COMPAT: 0 или 1.", "config")
    context = ssl.create_default_context()
    if mode == "1":
        context.verify_flags &= ~getattr(ssl, "VERIFY_X509_STRICT", 0)
    return context


def openrouter_opener():
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    return urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=tls_context()))


def tls_environment():
    return {"python": sys.version.split()[0], "openssl": ssl.OPENSSL_VERSION,
            "os": platform.system(), "https_proxy_configured": bool(urllib.request.getproxies().get("https")),
            "tls_compat": os.environ.get("HISTOPLAN_TLS_COMPAT", "0") == "1"}


def check_tls():
    """Read a complete public response: no key, generation, ledger or retry."""
    request = urllib.request.Request("https://openrouter.ai/api/v1/models",
                                     headers={"User-Agent": "HistoPlan-TLS-check"})
    with openrouter_opener().open(request, timeout=15) as response:
        content = response.read(8_000_001)
    if len(content) > 8_000_000:
        raise ModelError("Каталог превышает диагностический предел 8 МБ; полное чтение не подтверждено.", "diagnostic_limit")
    try:
        json.loads(content)
    except (ValueError, UnicodeError):
        raise ModelError("Ответ публичного каталога получен, но это не полный корректный JSON.", "invalid_response") from None
    return "TLS: OK. Полный JSON каталога прочитан: %s байт. Генерация не запускалась." % len(content)


class UsageLedger:
    """Счётчик попыток этого приложения. Не содержит ключа или пользовательских данных."""
    def __init__(self, path=None, limit=None, day_fn=None):
        self.path = Path(path) if path is not None else ROOT / ".local" / "openrouter-usage.sqlite3"
        self.limit = limit if limit is not None else setting("HISTOPLAN_DAILY_LIMIT", 30, 0, 100000, integer=True)
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 0:
            raise ModelError("Некорректный суточный предел приложения.", "config")
        self.day_fn = day_fn or (lambda: datetime.now(timezone.utc).date().isoformat())

    def connect(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(self.path), timeout=1)
            db.execute("CREATE TABLE IF NOT EXISTS usage (key_id TEXT, day TEXT, calls INTEGER NOT NULL, PRIMARY KEY (key_id, day))")
            return db
        except (OSError, sqlite3.Error):
            raise ModelError("Не удалось открыть локальный счётчик запросов. Проверьте права на папку .local.", "counter") from None

    def status(self, key_id):
        day = self.day_fn()
        try:
            db = self.connect()
            try:
                row = db.execute("SELECT calls FROM usage WHERE key_id=? AND day=?", (key_id, day)).fetchone()
            finally:
                db.close()
        except sqlite3.Error:
            raise ModelError("Локальный счётчик запросов занят. Повторите позже.", "counter") from None
        used = row[0] if row else 0
        return {"used": used, "limit": self.limit, "remaining": max(0, self.limit-used), "day": day,
                "timezone": "UTC", "scope": "this_application"}

    def reserve(self, key_id):
        day = self.day_fn()
        try:
            db = self.connect()
            try:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT calls FROM usage WHERE key_id=? AND day=?", (key_id, day)).fetchone()
                used = row[0] if row else 0
                if used >= self.limit:
                    raise ModelError("Локальный лимит исчерпан: %s/%s запросов за сегодня (UTC). Новый вызов не отправлен." % (used, self.limit), "daily_limit")
                db.execute("INSERT INTO usage (key_id, day, calls) VALUES (?,?,?) ON CONFLICT(key_id,day) DO UPDATE SET calls=excluded.calls", (key_id, day, used+1))
                db.commit()
            finally:
                db.close()
        except sqlite3.Error:
            raise ModelError("Не удалось сохранить расход запросов. Новый вызов не отправлен.", "counter") from None

    def set_used_floor(self, key_id, used):
        if isinstance(used, bool) or not isinstance(used, int) or used < 0:
            raise ModelError("Уже использованные запросы: нужно целое неотрицательное число.", "config")
        day = self.day_fn()
        try:
            db = self.connect()
            try:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT calls FROM usage WHERE key_id=? AND day=?", (key_id, day)).fetchone()
                count = max(used, row[0] if row else 0)
                db.execute("INSERT INTO usage (key_id,day,calls) VALUES (?,?,?) ON CONFLICT(key_id,day) DO UPDATE SET calls=excluded.calls", (key_id, day, count))
                db.commit()
            finally:
                db.close()
        except sqlite3.Error:
            raise ModelError("Не удалось сохранить начальный расход запросов.", "counter") from None


class RuleReviewer:
    """Второй агент: выбирает действие по проверенным ограничениям, без API-вызова."""
    @staticmethod
    def respond(context):
        if context["plan_issues"]:
            return {"decision": "revise", "message": "В протоколе есть замечания. Исправьте их в следующем запросе.",
                    "changes": context["plan_issues"], "source": "rules"}
        if context["manifest_audit"]["blockers"]:
            return {"decision": "ask_data", "message": "План предварительный. Нужно дополнить или исправить реестр.",
                    "changes": context["manifest_audit"]["blockers"], "source": "rules"}
        return {"decision": "accept", "message": "Проверки протокола и реестра пройдены. Начните с пилота.",
                "changes": [], "source": "rules"}


def compact_context(context):
    data = copy.deepcopy(context)
    audit = data.get("manifest_audit")
    if isinstance(audit, dict):
        for name, count in (("blockers", 6), ("missing", 6), ("overlaps", 3)):
            values = audit.get(name)
            if isinstance(values, list):
                audit[name + "_total"] = len(values)
                audit[name] = values[:count]
        for key in ("blockers", "missing"):
            audit[key] = [str(x)[:350] for x in audit.get(key, [])]
        for event in audit.get("overlaps", []):
            for key, value in list(event.items()):
                if isinstance(value, list) and key != "splits":
                    event[key] = value[:2]
    previous = data.get("previous_plan")
    if isinstance(previous, dict):
        data["previous_plan"] = {key: previous[key] for key in ("objective", "baseline", "split", "metrics", "protocol") if key in previous}
    feedback = data.get("feedback")
    if isinstance(feedback, dict):
        data["feedback"] = {"decision": feedback.get("decision"), "message": str(feedback.get("message", ""))[:500],
                            "changes": [str(x)[:300] for x in feedback.get("changes", [])[:6]]}
    return data


class OpenRouter:
    mode = "live"
    max_planner_calls_per_turn = 1

    def __init__(self, key=None, model=None, ledger=None, review_mode=None):
        self.key = key if key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        self.model = model or os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)
        self.calls, self.attempts = [], []
        if not self.key:
            raise ModelError("Не указан ключ OpenRouter. Введите его при запуске в Terminal.", "config")
        self.review_mode = review_mode or os.environ.get("HISTOPLAN_REVIEWER", "rules")
        if self.review_mode not in ("rules", "llm"):
            raise ModelError("HISTOPLAN_REVIEWER: rules или llm.", "config")
        self.ledger = ledger if ledger is not None else UsageLedger()
        self.timeout = setting("HISTOPLAN_TIMEOUT_SECONDS", 45, 1, 50)
        self.max_tokens = setting("HISTOPLAN_MAX_TOKENS", 1600, 700, 5000, integer=True)
        self.key_id = hashlib.sha256(self.key.encode("utf-8")).hexdigest()[:20]
        self.scope = (self.key_id, self.model)
        self.deadline, self.turn_calls = None, 0
        self.begin_turn()

    def begin_turn(self):
        self.deadline = time.monotonic() + self.timeout
        self.turn_calls = 0

    def usage_status(self):
        data = self.ledger.status(self.key_id)
        data.update({"request_timeout_seconds": self.timeout, "review_mode": self.review_mode,
                     "max_calls_per_action": 1 if self.review_mode == "rules" else 2})
        return data

    def clean_message(self, message):
        value = str(message).replace(self.key, "[ключ скрыт]")
        value = re.sub(r"sk-or-v1-[A-Za-z0-9_-]+", "[ключ скрыт]", value)
        return " ".join(value.split())[:750]

    def http_error(self, exc):
        raw = exc.read(16000).decode("utf-8", errors="replace")
        detail = ""
        try:
            data = json.loads(raw)
            error = data.get("error", {})
            detail = error.get("message", "") if isinstance(error, dict) else str(error)
            if not detail and isinstance(data.get("message"), str):
                detail = data["message"]
            if not detail and isinstance(data.get("detail"), str):
                detail = data["detail"]
            metadata = error.get("metadata", {}) if isinstance(error, dict) else {}
            provider_raw = metadata.get("raw") if isinstance(metadata, dict) else None
            if isinstance(provider_raw, str):
                try:
                    inner = json.loads(provider_raw)
                    nested = inner.get("error", inner) if isinstance(inner, dict) else {}
                    provider_detail = nested.get("message") if isinstance(nested, dict) else None
                    if isinstance(provider_detail, str) and provider_detail != detail:
                        detail = (str(detail) + " / " + provider_detail).strip(" / ")
                except ValueError:
                    pass
        except (ValueError, TypeError, AttributeError):
            title = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
            if title:
                detail = html.unescape(re.sub(r"<[^>]+>", "", title.group(1)))
        if not detail and raw.strip() and not raw.lstrip().startswith(("{", "[")):
            plain = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", raw, flags=re.I | re.S)
            detail = html.unescape(re.sub(r"<[^>]+>", " ", plain))
        detail = self.clean_message(detail)
        hints = {401: "Проверьте ключ и его доступ.", 403: "Доступ к модели или провайдеру запрещён; ожидание не поможет.",
                 404: "Проверьте ID и доступность модели.", 429: "Достигнут лимит или частота запросов сервиса. Автоповторов нет."}
        message = "OpenRouter HTTP %s. %s" % (exc.code, hints.get(exc.code, "Запрос не выполнен."))
        if detail:
            message += " Причина сервиса: " + detail
        if exc.code in (401, 403, 404):
            message += " После исправления настроек перезапустите приложение."
            with _ACCESS_LOCK:
                _DENIED[self.scope] = (None, message)
        if exc.code == 429:
            try:
                seconds = min(86400, max(1, int(exc.headers.get("Retry-After", "60"))))
            except (TypeError, ValueError, AttributeError):
                seconds = 60
            with _ACCESS_LOCK:
                _DENIED[self.scope] = (time.monotonic()+seconds, message)
        return ModelError(message, "http_%s" % exc.code)

    def save_invalid_response(self, text, raw, choice, error):
        def redact(value):
            value = str(value).replace(self.key, "[ключ скрыт]")
            return re.sub(r"sk-or-v1-[A-Za-z0-9_-]+", "[ключ скрыт]", value)
        details = {"returned_model": redact(raw.get("model", "")),
                   "request_id": redact(raw.get("id", "")),
                   "finish_reason": redact(choice.get("finish_reason", "")),
                   "parse_error": self.clean_message(error)}
        diagnostic = dict(details, content=redact(final_content(text)), requested_model=self.model)
        try:
            folder = self.ledger.path.parent / "diagnostics"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / ("invalid-json-" + uuid.uuid4().hex + ".json")
            with path.open("x", encoding="utf-8") as output:
                os.chmod(path, 0o600)
                json.dump(diagnostic, output, ensure_ascii=False, indent=2)
            details["diagnostic_file"] = ".local/diagnostics/" + path.name
        except OSError:
            details["diagnostic_error"] = "Не удалось сохранить ответ на диск."
        return details

    def transport_error(self, exc, phase, started, timeout):
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        details = {"phase": phase, "elapsed_seconds": round(time.monotonic() - started, 2),
                   "timeout_seconds": round(timeout, 2), "exception_type": type(reason).__name__,
                   "reason": self.clean_message(reason)}
        if isinstance(reason, TimeoutError):
            kind = "timeout"
            stage = "соединение или ожидание заголовков" if phase == "connection_or_headers" else "чтение ответа"
            message = "За %.1f с не получен полный ответ OpenRouter (этап: %s)." % (details["elapsed_seconds"], stage)
        elif isinstance(reason, ssl.SSLError):
            kind = "tls"
            message = "Ошибка защищённого соединения с OpenRouter (TLS)."
        else:
            kind = "network"
            message = "Сбой соединения с OpenRouter."
        if details["reason"]:
            message += " Причина: " + details["reason"]
        if kind == "tls" and "DECRYPTION_FAILED_OR_BAD_RECORD_MAC" in str(reason):
            details["tls_record_error"] = True
            message += " Сбой целостности TLS-записи; данные test этим сообщением не проверяются."
        if kind == "tls" and "Missing Authority Key Identifier" in str(reason):
            message += " Для проверки совместимости: python3 app.py --check-tls --tls-compat."
        message += " Автоповтора нет; попытка учтена в локальном лимите."
        return ModelError(message, kind, details)

    def _request(self, request, timeout):
        started = time.monotonic()
        phase = "connection_or_headers"
        try:
            with openrouter_opener().open(request, timeout=timeout) as response:
                phase = "response_body"
                raw = json.loads(response.read(2_000_000))
            if raw.get("error"):
                raise ModelError("Сервис вернул ошибку: " + self.clean_message(raw["error"].get("message", "без описания")), "provider")
            choice = raw["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                if choice.get("finish_reason") == "length":
                    raise ModelError("Модель достигла лимита генерации без готового JSON. Выберите более быструю текстовую модель. Автоповтора нет.", "output_limit")
                raise ModelError("Модель вернула пустой ответ. Повтор автоматически не отправляется.", "empty_response")
            try:
                answer = decode_model_json(text)
            except ValueError as exc:
                details = self.save_invalid_response(text, raw, choice, exc)
                if choice.get("finish_reason") == "length":
                    raise ModelError("Ответ не поместился в лимит токенов. Автоповтора нет; диагностика в журнале.",
                                     "output_limit", details) from None
                raise ModelError("Не удалось разобрать JSON модели. Автоповтора нет; диагностика в журнале.",
                                 "invalid_json", details) from None
            return answer, raw.get("model"), raw.get("id")
        except urllib.error.HTTPError as exc:
            raise self.http_error(exc) from None
        except ModelError:
            raise
        except (urllib.error.URLError, OSError) as exc:
            raise self.transport_error(exc, phase, started, timeout) from None
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            raise ModelError("Не удалось прочитать ответ OpenRouter. Автоповтора нет.", "invalid_response") from None

    def respond(self, role, context):
        if role == "reviewer" and self.review_mode == "rules":
            return RuleReviewer.respond(context)
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise ModelError("Закончилось время на это обращение. Новый запрос не отправлен.", "timeout")
        max_calls = 1 if self.review_mode == "rules" else 2
        if self.turn_calls >= max_calls:
            raise ModelError("Лимит сетевых вызовов на это действие достигнут. Автоматической доработки через LLM нет.", "action_limit")
        with _ACCESS_LOCK:
            denied = _DENIED.get(self.scope)
            if denied and (denied[0] is None or denied[0] > time.monotonic()):
                raise ModelError(denied[1] + " Новый вызов не отправлен.", "access_blocked")
            if denied:
                _DENIED.pop(self.scope, None)
            if self.scope in _INFLIGHT:
                raise ModelError("Предыдущий вызов ещё завершает соединение. Новый запрос не отправлен.", "inflight")
            _INFLIGHT.add(self.scope)
        try:
            prompt = (ROOT / "prompts" / (role + ".txt")).read_text(encoding="utf-8")
            body = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens if role == "planner" else 350,
                    "reasoning": {"enabled": False},
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": prompt},
                                 {"role": "user", "content": json.dumps(compact_context(context), ensure_ascii=False)}]}
            request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                      headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json", "X-Title": "HistoPlan coursework"})
            self.ledger.reserve(self.key_id)
        except Exception:
            with _ACCESS_LOCK:
                _INFLIGHT.discard(self.scope)
            raise
        request_settings = {key: body[key] for key in ("model", "temperature", "max_tokens", "reasoning", "response_format")}
        request_settings.update({"stream": False, "python_version": sys.version.split()[0],
                                 "https_proxy_configured": bool(urllib.request.getproxies().get("https")),
                                 "tls_compat": os.environ.get("HISTOPLAN_TLS_COMPAT", "0") == "1",
                                 "openssl_version": ssl.OPENSSL_VERSION})
        self.turn_calls += 1
        attempt = {"role": role, "requested_model": self.model, "status": "pending"}
        self.attempts.append(attempt)
        result_queue = queue.Queue(maxsize=1)
        def work():
            try:
                result_queue.put((True, self._request(request, max(.1, self.deadline-time.monotonic()))))
            except Exception as exc:
                result_queue.put((False, exc if isinstance(exc, ModelError) else ModelError("Ошибка соединения с моделью.", "network")))
            finally:
                with _ACCESS_LOCK:
                    _INFLIGHT.discard(self.scope)
        thread = threading.Thread(target=work, daemon=True)
        waiting_started = time.monotonic()
        thread.start()
        try:
            ok, value = result_queue.get(timeout=max(.001, self.deadline-time.monotonic()))
        except queue.Empty:
            attempt["status"] = "timeout"
            raise ModelError("За %s с не получен полный ответ OpenRouter. Ожидание остановлено; автоповтора нет. Эта попытка учтена в лимите." % int(self.timeout), "timeout",
                             {"phase": "waiting_response", "elapsed_seconds": round(time.monotonic() - waiting_started, 2),
                              "timeout_seconds": self.timeout, "request_settings": request_settings}) from None
        if not ok:
            value.details["request_settings"] = request_settings
            attempt.update({"status": "error", "error_kind": value.kind, "message": str(value)})
            raise value
        answer, returned_model, request_id = value
        attempt["status"] = "ok"
        self.calls.append({"role": role, "requested_model": self.model, "returned_model": returned_model,
                           "request_id": request_id, "response": answer})
        return answer


def example_plan(brief):
    budget = brief["time_budget_hours"] * 60
    return {"objective": brief["research_question"],
            "baseline": {"model": "resnet18_frozen" if brief["hardware"] == "cpu" else "mobilenet_v3_small",
                         "rationale": "Начать с простого baseline; на CPU обучать линейную голову над замороженными признаками."},
            "split": {"unit": "patient", "strategy": "use_existing_after_audit",
                      "rationale": "Использовать существующие split только после аудита patient_id."},
            "metrics": {"primary": "macro_f1", "secondary": ["per_class_recall", "confusion_matrix"],
                        "rationale": "Оценить каждый класс, не ограничиваясь общей accuracy."},
            "protocol": {"seed": brief.get("seed", 42), "max_epochs": 5, "pilot_minutes": min(10, budget / 5),
                         "augmentation_scope": "train_only", "preprocessing_fit": "train_only",
                         "model_selection": "validation_only", "test_policy": "once_after_selection",
                         "stop_at_budget": True},
            "steps": ["Проверить лицензию, происхождение данных и смысл меток классов.",
                      "Получить полный реестр и исключить пересечения пациентов между train, validation и test.",
                      "Зафиксировать resize 224×224; все обучаемые параметры обработки оценивать только по train.",
                      "Загрузить разрешённые предобученные веса; на CPU заморозить экстрактор и обучать линейную голову.",
                      "Выполнить пилот на части train, измерить время; при необходимости сократить объём и число эпох.",
                      "Обучать в пределах бюджета, выбирать checkpoint и гиперпараметры только по validation.",
                      "Один раз оценить выбранную модель на test и сохранить метрики по классам."],
            "reproducibility": ["Версии Python, ML-библиотек, ОС и сведения об оборудовании.",
                                "Реестр с patient_id и версия исходных данных.",
                                "Конфигурация обработки, seed, лимит времени и число эпох.",
                                "Журнал обучения, checkpoint и результаты validation/test."],
            "limitations": ["Время полного обучения неизвестно до пилотного замера.",
                            "Веса могут требовать загрузки; пригодность признаков для гистологии требует измерений.",
                            "Небольшой учебный реестр не доказывает статистическую надёжность или клиническую применимость."]}


class DemoProvider:
    """Детерминированная демонстрация протокола, НЕ результаты языковой модели."""
    mode, model = "demo", "локальные правила; LLM не вызывается"
    review_mode, max_planner_calls_per_turn = "rules", 2

    def __init__(self):
        self.calls = []

    def respond(self, role, context):
        if role == "planner":
            if context["required_missing"]:
                return {"action": "ask", "question": "Укажите: " + "; ".join(context["required_missing"]) + "."}
            plan = example_plan(context["brief"])
            if context.get("feedback"):
                if context["manifest_audit"]["status"] == "leakage":
                    plan["split"]["strategy"] = "group_stratified_resplit"
                return {"action": "propose", "plan": plan}
            if context.get("previous_plan"):
                plan = copy.deepcopy(context["previous_plan"])
                fresh = example_plan(context["brief"])
                # Явное изменение условий обновляет baseline и бюджет; ошибки старого плана не переносятся.
                plan.update(fresh)
                return {"action": "propose", "plan": plan}
            # Контролируемый ошибочный первый черновик нужен, чтобы показать влияние рецензента.
            plan["split"]["unit"] = "image"
            plan["metrics"]["primary"] = "accuracy"
            return {"action": "propose", "plan": plan}
        if context["plan_issues"]:
            return {"decision": "revise",
                    "message": "Разделяйте по patient_id; замените accuracy на macro_f1 или balanced_accuracy.",
                    "changes": context["plan_issues"]}
        if context["manifest_audit"]["blockers"]:
            return {"decision": "ask_data", "message": "План исправлен. До запуска устраните замечания к данным.",
                    "changes": context["manifest_audit"]["blockers"]}
        return {"decision": "accept", "message": "Протокол согласован по представленным условиям и реестру. Начните с пилота.",
                "changes": []}

