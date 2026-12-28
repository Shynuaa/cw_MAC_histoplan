"""Сохраняет реальный локальный или новый сетевой сеанс HistoPlan."""
import argparse
import getpass
import json
import os
from agents import ROOT, DemoProvider, OpenRouter
from workflow import Session


def run(live=False):
    if live and not os.environ.get("OPENROUTER_API_KEY"):
        key = getpass.getpass("Ключ OpenRouter (ввод скрыт): ")
        provider = OpenRouter(key)
    else:
        provider = OpenRouter() if live else DemoProvider()
    session = Session(provider)
    transcript = ["HistoPlan — " + ("LIVE / OpenRouter" if live else "DEMO / локальные правила, LLM не вызывается"),
                  "Демонстрационные данные вымышлены; обучение классификатора не выполнялось."]
    results = []
    for i, name in enumerate(("initial.json", "continued.json"), 1):
        packet = json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))
        result = session.turn(packet["request"], packet["brief"], packet["manifest"], True)
        results.append(result)
        transcript += ["", "ОБРАЩЕНИЕ %s" % i, "Пользователь: " + packet["request"],
                       "Приложение: " + result["text"]]
        if result["plan"]:
            p = result["plan"]
            transcript += ["Baseline: " + p["baseline"]["model"],
                           "Единица разделения: " + p["split"]["unit"],
                           "Основная метрика: " + p["metrics"]["primary"],
                           "Рецензент: " + result["review"]["message"]]
            transcript += ["Замечание: " + x for x in result["review"]["changes"]]
        transcript += ["Статус: " + result["status"],
                       "Память: " + json.dumps(result["memory"]["brief"], ensure_ascii=False)]
    out = ROOT / "examples" / ("live" if live else "demo")
    out.mkdir(parents=True, exist_ok=True)
    (out / "session.json").write_text(json.dumps(session.export(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "transcript.txt").write_text("\n".join(transcript) + "\n", encoding="utf-8")
    if results[-1]["plan"]:
        (out / "plan.md").write_text(results[-1]["markdown"], encoding="utf-8")
    print("\n".join(transcript))
    print("\nСохранено в", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="реальные запросы обеих ролей к OpenRouter")
    run(parser.parse_args().live)

