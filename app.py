"""Локальное веб-приложение HistoPlan: python3 app.py --demo."""
import argparse
import getpass
import json
import os
import urllib.error
import secrets
import threading
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from workflow import Session
from agents import DemoProvider, OpenRouter, ModelError, ROOT, UsageLedger, check_tls, tls_environment
from tools import InputError, load_manifest

MAX_BODY = 2_000_000


def make_handler(provider_factory):
    sessions = {}
    registry_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def session(self):
            c = SimpleCookie()
            try:
                c.load(self.headers.get("Cookie", ""))
            except Exception:
                c = SimpleCookie()
            sid = c["histoplan"].value if "histoplan" in c else ""
            with registry_lock:
                if sid not in sessions:
                    if len(sessions) >= 100:
                        raise InputError("Достигнут лимит сеансов. Перезапустите локальное приложение.")
                    sid = secrets.token_hex(24)
                    sessions[sid] = (Session(provider_factory()), threading.Lock())
                self.sid = sid
                return sessions[sid]

        def send_json(self, value, status=200):
            self.send_bytes(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

        def send_bytes(self, body, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if hasattr(self, "sid"):
                self.send_header("Set-Cookie", "histoplan=" + self.sid + "; HttpOnly; SameSite=Strict; Path=/")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                if self.path == "/":
                    self.send_bytes((ROOT / "static/index.html").read_bytes(), "text/html; charset=utf-8")
                elif self.path == "/api/state":
                    s, lock = self.session()
                    with lock:
                        self.send_json({"mode": s.provider.mode, "model": s.provider.model, "memory": s.state(), "manifest": s.manifest, "usage": s.usage()})
                elif self.path in ("/api/sample/initial", "/api/sample/continued"):
                    name = "initial.json" if self.path.endswith("initial") else "continued.json"
                    self.send_bytes((ROOT / "data" / name).read_bytes(), "application/json; charset=utf-8")
                elif self.path == "/api/log":
                    s, lock = self.session()
                    with lock:
                        self.send_json(s.export())
                else:
                    self.send_json({"error": "Не найдено."}, 404)
            except (InputError, ModelError) as exc:
                self.send_json({"error": str(exc)}, 400)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                self.send_json({"error": "Недопустимый источник запроса."}, 403)
                return
            s = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY:
                    raise InputError("Допустимый размер запроса — до 2 МБ.")
                p = json.loads(self.rfile.read(length))
                if not isinstance(p, dict):
                    raise InputError("Нужен JSON-объект.")
                s, lock = self.session()
                with lock:
                    if self.path == "/api/reset":
                        with registry_lock:
                            sessions[self.sid] = (Session(provider_factory()), threading.Lock())
                        self.send_json({"ok": True})
                    elif self.path == "/api/turn":
                        if not isinstance(p.get("complete", False), bool) or not isinstance(p.get("global_ids", False), bool):
                            raise InputError("Подтверждения должны быть логическими значениями.")
                        replace = "manifest_text" in p
                        manifest = load_manifest(p["manifest_text"], p.get("kind", "json"), p.get("complete", False), p.get("global_ids", False)) if replace else None
                        answer = s.turn(p.get("request"), p.get("brief_update", {}), manifest, replace)
                        answer["events"] = s.export()["events"]
                        self.send_json(answer)
                    else:
                        self.send_json({"error": "Не найдено."}, 404)
            except (InputError, ModelError, ValueError, UnicodeError, TypeError) as exc:
                body = {"error": str(exc)}
                if isinstance(exc, ModelError):
                    body["error_kind"] = exc.kind
                if s is not None:
                    body["usage"] = s.usage()
                    body["events"] = s.export()["events"]
                self.send_json(body, 400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description="HistoPlan — планирование эксперимента по гистологии")
    parser.add_argument("--demo", action="store_true", help="локальные правила, без LLM")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--model", default=None, help="явно выбранный ID модели OpenRouter")
    parser.add_argument("--daily-limit", type=int, default=None, help="локальный предел запросов в сутки; по умолчанию 30")
    parser.add_argument("--used-today", type=int, default=None, help="сколько запросов уже использовано сегодня; счётчик можно только увеличить")
    parser.add_argument("--tls-compat", action="store_true", help="совместимость цепочек TLS без X509_STRICT; проверка CA и имени сервера сохраняется")
    parser.add_argument("--check-tls", action="store_true", help="проверить TLS по публичному каталогу без ключа и генерации")
    args = parser.parse_args()
    if args.tls_compat:
        os.environ["HISTOPLAN_TLS_COMPAT"] = "1"
    if args.check_tls:
        print(json.dumps(tls_environment(), ensure_ascii=False, indent=2))
        try:
            print(check_tls())
        except (OSError, ModelError) as exc:
            print("TLS-проверка не пройдена:", str(exc))
            raise SystemExit(1)
        return
    if args.demo:
        factory = DemoProvider
    else:
        key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("Ключ OpenRouter (ввод скрыт): ")
        model = args.model or os.environ.get("OPENROUTER_MODEL")
        ledger = UsageLedger(limit=args.daily_limit) if args.daily_limit is not None else UsageLedger()
        configured = OpenRouter(key, model, ledger=ledger)
        if args.used_today is not None:
            ledger.set_used_floor(configured.key_id, args.used_today)
        factory = lambda: OpenRouter(key, model, ledger=ledger)
    server = ThreadingHTTPServer(("localhost", args.port), make_handler(factory))
    url = "http://localhost:%s" % server.server_port
    print("HistoPlan:", url, flush=True)
    print("Режим:", "ДЕМО — без LLM" if args.demo else "LLM через OpenRouter", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСервер остановлен.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

