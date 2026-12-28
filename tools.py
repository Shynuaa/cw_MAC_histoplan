import copy
import csv
import hashlib
import io
import json

SPLITS = ("train", "validation", "test")
BRIEF_KEYS = ("research_question", "dataset", "classes", "hardware", "time_budget_hours", "seed")


class InputError(ValueError):
    pass


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def merge_brief(previous, update):
    if not isinstance(update, dict) or set(update) - set(BRIEF_KEYS):
        raise InputError("Неизвестные поля условий эксперимента.")
    brief = copy.deepcopy(previous)
    for key, value in update.items():
        if key in ("research_question", "dataset"):
            if not isinstance(value, str) or len(value) > 2000:
                raise InputError(key + ": нужна строка длиной до 2000 символов.")
            value = value.strip()
        elif key == "classes":
            if not isinstance(value, list) or not 0 <= len(value) <= 20 or any(not isinstance(x, str) or not x.strip() or len(x) > 80 for x in value):
                raise InputError("classes: до 20 непустых названий классов.")
            value = [x.strip() for x in value]
            if len(set(value)) != len(value):
                raise InputError("Названия классов должны различаться.")
        elif key == "hardware":
            if value not in ("cpu", "gpu", "unknown", ""):
                raise InputError("hardware: cpu, gpu или unknown.")
        elif key == "time_budget_hours":
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1000):
                raise InputError("Бюджет: число от 0 до 1000 часов, не включая 0.")
        elif key == "seed":
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2**32-1:
                raise InputError("seed: целое число от 0 до 4294967295.")
        brief[key] = value
    brief.setdefault("seed", 42)
    return brief


def missing_brief(brief):
    names = {"research_question": "исследовательский вопрос", "dataset": "название или описание датасета",
             "classes": "не менее двух классов", "hardware": "доступное оборудование CPU/GPU",
             "time_budget_hours": "бюджет времени"}
    missing = []
    for key, label in names.items():
        value = brief.get(key)
        if not value or key == "classes" and len(value) < 2 or key == "hardware" and value == "unknown":
            missing.append(label)
    return missing


def load_manifest(text, kind="json", complete=False, global_ids=False):
    if text is None:
        return None
    if not isinstance(text, str):
        raise InputError("Реестр должен быть текстом JSON/CSV.")
    if not text.strip():
        return None
    if kind == "csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or not {"sample_id", "patient_id", "split", "label"}.issubset(reader.fieldnames):
            raise InputError("CSV: нужны sample_id,patient_id,split,label; site необязателен.")
        records = list(reader)
        if any(None in r for r in records):
            raise InputError("Лишние столбцы в CSV.")
        obj = {"records": records, "complete_splits": list(SPLITS) if complete else [],
               "global_patient_ids": global_ids}
    elif kind == "json":
        try:
            obj = json.loads(text)
        except (ValueError, TypeError):
            raise InputError("Не удалось прочитать JSON.") from None
    else:
        raise InputError("Поддерживаются только json и csv.")
    return validate_manifest(obj)


def validate_manifest(obj):
    if not isinstance(obj, dict) or not isinstance(obj.get("records"), list) or len(obj["records"]) > 20000:
        raise InputError("Нужен объект с records: списком до 20 000 записей.")
    complete, global_ids = obj.get("complete_splits", []), obj.get("global_patient_ids", False)
    if not isinstance(complete, list) or any(x not in SPLITS for x in complete) or not isinstance(global_ids, bool):
        raise InputError("Проверьте complete_splits и global_patient_ids.")
    clean = {"complete_splits": sorted(set(complete)), "global_patient_ids": global_ids, "records": []}
    for i, row in enumerate(obj["records"], 1):
        if not isinstance(row, dict):
            raise InputError("Запись %s должна быть объектом." % i)
        r = {}
        for key in ("sample_id", "patient_id", "split", "label", "site"):
            value = row.get(key, "")
            if value is None and key in ("patient_id", "label", "site"):
                value = ""
            if not isinstance(value, str) or len(value) > 160:
                raise InputError("Запись %s: %s — строка до 160 символов." % (i, key))
            r[key] = value.strip()
        if not r["sample_id"] or r["split"] not in SPLITS:
            raise InputError("Запись %s: нужны sample_id и split train/validation/test." % i)
        r["row"] = i
        clean["records"].append(r)
    return clean


def inspect_manifest(manifest, classes):
    """Инструмент возвращает статистику, свидетельства и недостающие сведения."""
    if manifest is None:
        return {"version": None, "status": "not_provided", "blockers": ["Реестр данных не предоставлен."],
                "records": 0, "patients": 0, "counts": {}, "class_counts": {}, "overlaps": [], "missing": []}
    m = validate_manifest(manifest)
    groups = {s: {} for s in SPLITS}
    counts = {s: 0 for s in SPLITS}
    class_counts = {s: {c: 0 for c in classes} for s in SPLITS}
    blockers, missing, seen = [], [], set()
    for r in m["records"]:
        counts[r["split"]] += 1
        if r["sample_id"] in seen:
            blockers.append("Повтор sample_id %s (запись %s)." % (r["sample_id"], r["row"]))
        seen.add(r["sample_id"])
        if not r["patient_id"]:
            missing.append("patient_id в записи %s" % r["row"])
        else:
            groups[r["split"]].setdefault(r["patient_id"], []).append(
                {"row": r["row"], "site": r["site"], "sample_id": r["sample_id"]})
        if r["label"] not in classes:
            missing.append("известная метка класса в записи %s" % r["row"])
        else:
            class_counts[r["split"]][r["label"]] += 1
    for s in SPLITS:
        if s not in m["complete_splits"]:
            missing.append("полный список %s" % s)
        if s in m["complete_splits"]:
            for c in classes:
                if not class_counts[s][c]:
                    blockers.append("В %s нет представленных примеров класса %s." % (s, c))
    if not m["global_patient_ids"]:
        missing.append("подтверждение общей системы patient_id между источниками")
    overlaps = []
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        for patient in sorted(set(groups[a]) & set(groups[b])):
            overlaps.append({"patient_id": patient, "splits": [a, b], a: groups[a][patient], b: groups[b][patient]})
    if overlaps and m["global_patient_ids"]:
        blockers.append("Один пациент встречается в разных split: " + ", ".join(sorted({x["patient_id"] for x in overlaps})) + ".")
    if missing:
        blockers.append("Не хватает: " + "; ".join(missing) + ".")
    status = "leakage" if overlaps and m["global_patient_ids"] else "incomplete" if blockers else "disjoint"
    return {"version": digest(m), "status": status, "records": len(m["records"]),
            "patients": len(set().union(*(set(x) for x in groups.values()))),
            "counts": counts, "class_counts": class_counts, "overlaps": overlaps,
            "missing": missing, "blockers": blockers,
            "note": "Полнота и единый смысл ID заявлены пользователем; изображения и правильность меток не проверялись."}


def check_plan(plan, brief):
    """Независимая проверка обязательных свойств протокола, без прогноза качества."""
    if not isinstance(plan, dict):
        return ["План должен быть JSON-объектом."]
    issues = []
    baseline = plan.get("baseline", {})
    split = plan.get("split", {})
    metrics = plan.get("metrics", {})
    protocol = plan.get("protocol", {})
    if any(not isinstance(x, dict) for x in (baseline, split, metrics, protocol)):
        return ["Разделы baseline, split, metrics, protocol должны быть объектами."]
    if baseline.get("model") not in ("resnet18_frozen", "mobilenet_v3_small", "tiny_cnn"):
        issues.append("Выберите поддержанный baseline: resnet18_frozen, mobilenet_v3_small или tiny_cnn.")
    if split.get("unit") != "patient":
        issues.append("Разделение должно выполняться по patient_id, а не по изображениям.")
    if split.get("strategy") not in ("use_existing_after_audit", "group_stratified_resplit"):
        issues.append("Нужна явная стратегия использования или пересборки split.")
    if metrics.get("primary") not in ("macro_f1", "balanced_accuracy"):
        issues.append("Основная метрика должна учитывать классы: macro_f1 или balanced_accuracy.")
    secondary = metrics.get("secondary", [])
    if not isinstance(secondary, list) or not {"per_class_recall", "confusion_matrix"}.issubset(set(x for x in secondary if isinstance(x, str))):
        issues.append("Нужны per_class_recall и confusion_matrix.")
    required = {"seed": brief.get("seed", 42), "augmentation_scope": "train_only",
                "preprocessing_fit": "train_only", "model_selection": "validation_only",
                "test_policy": "once_after_selection", "stop_at_budget": True}
    for key, expected in required.items():
        if type(protocol.get(key)) is not type(expected) or protocol.get(key) != expected:
            issues.append("Протокол: %s должен быть %s." % (key, expected))
    for key, limit in (("max_epochs", 100), ("pilot_minutes", (brief.get("time_budget_hours") or 0) * 60)):
        value = protocol.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= limit:
            issues.append("Проверьте %s: положительное значение в пределах бюджета." % key)
    if not isinstance(protocol.get("max_epochs"), int) or isinstance(protocol.get("max_epochs"), bool):
        issues.append("max_epochs должен быть целым числом.")
    if not isinstance(plan.get("objective"), str) or not plan["objective"].strip():
        issues.append("Нужна цель эксперимента.")
    for key in ("steps", "reproducibility", "limitations"):
        value = plan.get(key)
        if not isinstance(value, list) or not value or len(value) > 30 or any(not isinstance(x, str) or not x.strip() or len(x) > 3000 for x in value):
            issues.append("Нужен непустой список строк %s." % key)
    return issues

