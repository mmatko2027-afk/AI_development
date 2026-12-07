"""Прогін зразків рахунків і порівняння вилучених полів із expected.json."""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
import time
from app import extraction, images, llm

SAMPLES_DIR = Path("samples")
EVAL_DIR = Path("eval")
DEFAULT_RESULTS = EVAL_DIR / "results.json"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

CHECK_ALIASES = {
    "arithmetic_line": {"arithmetic"},
    "iban_checksum": {"iban_checksum", "iban_format"},
    "iban_registry": {"iban_registry"},
    "buyer": {"buyer"},
    "document_type": {"document_type"},
    "missing_required": {"required", "unreadable"},
}


def missing_expected_checks(expected_checks: list[str], issues: list[dict]) -> list[str]:
    actual_rules = {issue.get("rule") for issue in issues}
    missed = []
    for check_name in expected_checks:
        accepted = CHECK_ALIASES.get(check_name, {check_name})
        if not (actual_rules & accepted):
            missed.append(check_name)
    return missed

def norm_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("ʼ", "'").replace("’", "'").replace("`", "'")
    text = re.sub(r'[«»„“”"]', '"', text)
    text = re.sub(r"[—–−]", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def norm_code(value: object) -> str | None:
    if value is None:
        return None
    text = re.sub(r"\s+", "", str(value)).upper()
    return text or None


def norm_decimal(value: object) -> Decimal | None:
    if value is None:
        return None
    text = re.sub(r"\s+", "", str(value)).replace(",", ".")
    if not text:
        return None
    try:
        return Decimal(text).normalize()
    except InvalidOperation:
        return None


def norm_doc_type(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("invoice", "рахунок", "рахунок на оплату", "рахунок-фактура"):
        return "invoice"
    return "other"


def classify_field(expected: object, actual: object, kind: str) -> str:
    if kind == "doc_type":
        exp_n = norm_doc_type(expected)
        act_n = norm_doc_type(actual)
    elif kind == "code":
        exp_n = norm_code(expected)
        act_n = norm_code(actual)
    elif kind == "number":
        exp_n = norm_decimal(expected)
        act_n = norm_decimal(actual)
    else:
        exp_n = norm_text(expected)
        act_n = norm_text(actual)

    if exp_n is None and act_n is None:
        return "правильно"
    if exp_n is None and act_n is not None:
        return "вигадка"
    if exp_n is not None and act_n is None:
        return "пропуск"
    return "правильно" if exp_n == act_n else "помилка"


def compare_document(expected_fields: dict, doc: dict | None) -> dict[str, str]:
    doc = doc or {}
    exp_sup = expected_fields.get("supplier") or {}
    act_sup = doc.get("supplier") or {}
    exp_buy = expected_fields.get("buyer") or {}
    act_buy = doc.get("buyer") or {}

    results: dict[str, str] = {
        "document_type": classify_field(
            expected_fields.get("document_type"), doc.get("document_type"), "doc_type"
        ),
        "invoice_number": classify_field(
            expected_fields.get("number"), doc.get("invoice_number"), "text"
        ),
        "date": classify_field(
            expected_fields.get("date"), doc.get("date"), "text"
        ),
        "valid_until": classify_field(
            expected_fields.get("valid_until"), doc.get("valid_until"), "text"
        ),
        "supplier.name": classify_field(
            exp_sup.get("name"), act_sup.get("name"), "text"
        ),
        "supplier.code": classify_field(
            exp_sup.get("code"), act_sup.get("code"), "code"
        ),
        "supplier.iban": classify_field(
            exp_sup.get("iban"), act_sup.get("iban"), "code"
        ),
        "buyer.name": classify_field(
            exp_buy.get("name"), act_buy.get("name"), "text"
        ),
        "buyer.code": classify_field(
            exp_buy.get("code"), act_buy.get("code"), "code"
        ),
        "total_without_vat": classify_field(
            expected_fields.get("total_without_vat"),
            doc.get("total_without_vat"),
            "number",
        ),
        "vat": classify_field(expected_fields.get("vat"), doc.get("vat"), "number"),
        "total_due": classify_field(
            expected_fields.get("total"), doc.get("total_due"), "number"
        ),
    }

    exp_items = expected_fields.get("items") or []
    act_items = doc.get("items") or []
    max_len = max(len(exp_items), len(act_items))
    item_specs = (
        ("name", "text"),
        ("unit", "text"),
        ("quantity", "number"),
        ("price", "number"),
        ("amount", "number"),
    )
    for idx in range(max_len):
        exp_it = exp_items[idx] if idx < len(exp_items) else {}
        act_it = act_items[idx] if idx < len(act_items) else {}
        for col, kind in item_specs:
            results[f"items.{idx}.{col}"] = classify_field(
                exp_it.get(col), act_it.get(col), kind
            )

    return results


def load_expected() -> dict:
    expected = {}
    main_expected = SAMPLES_DIR / "expected.json"
    if main_expected.exists():
        expected.update(json.loads(main_expected.read_text(encoding="utf-8")))
    own_expected = SAMPLES_DIR / "own" / "expected.json"
    if own_expected.exists():
        own_data = json.loads(own_expected.read_text(encoding="utf-8"))
        for key, value in own_data.items():
            norm_key = key if key.startswith("own/") else f"own/{key}"
            expected[norm_key] = value
    return expected


def variant_of(rel_path: str, entry: dict) -> str:
    if entry.get("variant"):
        return entry["variant"]
    if rel_path.startswith("clean/"):
        return "clean"
    if rel_path.startswith("own/"):
        return "own"
    stem = Path(rel_path).stem
    return stem.rsplit("-", 1)[-1] if "-" in stem else "degraded"


def run_live(out_path: Path, delay: float = 5.0, resume: bool = False, limit: int | None = None) -> list[dict]:
    existing_records: dict[str, dict] = {}
    if resume and out_path.exists():
        for rec in json.loads(out_path.read_text(encoding="utf-8")):
            existing_records[rec["file"]] = rec

    records_by_file = dict(existing_records)
    calls_made = 0
    for folder_name in ("clean", "degraded", "own"):
        folder = SAMPLES_DIR / folder_name
        if not folder.exists():
            continue
        for file in sorted(folder.iterdir()):
            if file.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            rel = f"{folder_name}/{file.name}"
            existing = existing_records.get(rel)
            if existing is not None and existing.get("status") == "ok":
                print(f"Пропуск (вже є): {rel}")
                continue
            if limit is not None and calls_made >= limit:
                break

            if calls_made and delay > 0:
                time.sleep(delay)
            calls_made += 1

            print(f"Обробка {rel}...")
            content = file.read_bytes()
            try:
                res = extraction.process(content)
                record = {
                    "file": rel,
                    "status": "ok",
                    "decision": res.decision,
                    "reasons": res.reasons,
                    "document": res.document,
                    "issues": [asdict(i) for i in res.issues],
                    "image": res.image,
                    "model": res.model,
                    "elapsed": res.elapsed,
                    "usage": res.usage,
                    "raw_response": res.raw_response,
                }
            except (images.ImageError, llm.LLMError) as exc:
                print(f"  Помилка: {exc}")
                record = {
                    "file": rel,
                    "status": "error",
                    "error": str(exc),
                }
            records_by_file[rel] = record

            # Проміжне збереження, щоб не втратити прогрес при збої.
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(list(records_by_file.values()), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    print(f"\nЗбережено результати: {out_path}")
    return list(records_by_file.values())


def summarize(records: list[dict], expected_map: dict) -> None:
    stats = defaultdict(lambda: defaultdict(int))
    tokens_by_var = defaultdict(list)
    critical_stats = {
        "supplier.iban": [0, 0],
        "supplier.code": [0, 0],
        "total_due": [0, 0],
    }
    decision_matrix = defaultdict(int)
    

    for rec in records:
        rel = rec["file"]
        exp_entry = expected_map.get(rel)
        if not exp_entry:
            continue
        var = variant_of(rel, exp_entry)
        stats[var]["files"] += 1

        if rec.get("status") != "ok":
            stats[var]["api_errors"] += 1
            continue

        field_cmp = compare_document(exp_entry["fields"], rec.get("document"))
        bad_fields = []
        for fname, label in field_cmp.items():
            stats[var][label] += 1
            if label in ("помилка", "вигадка"):
                bad_fields.append(fname)
            if fname in critical_stats:
                critical_stats[fname][1] += 1
                if label == "правильно":
                    critical_stats[fname][0] += 1

        exp_dec = exp_entry.get("expected_decision")
        act_dec = rec.get("decision")
        decision_matrix[(exp_dec, act_dec)] += 1
        if exp_dec == act_dec:
            stats[var]["decision_match"] += 1


        missed_checks = missing_expected_checks(
            exp_entry.get("expected_checks") or [],
            rec.get("issues") or [],
        )

        if missed_checks:
            stats[var]["missed_checks"] += 1
            print(
                f"[НЕ СПРАЦЮВАЛИ ПРАВИЛА] {rel}: очікувалися {missed_checks}, "
                f"спрацювали {[i.get('rule') for i in (rec.get('issues') or [])]}"
            )
        if bad_fields:
            if act_dec != "auto":
                stats[var]["caught_by_rules"] += 1
            else:
                stats[var]["silent_errors"] += 1
                print(f"[ТИХА ПОМИЛКА] {rel}: {bad_fields}")

        prompt_tok = (rec.get("usage") or {}).get("prompt_tokens")
        if isinstance(prompt_tok, int):
            tokens_by_var[var].append(prompt_tok)

    print("\n=== Зведення по варіантах ===")
    header = (
        f"{'Варіант':<10} {'Файлів':>6} {'API збоїв':>9} {'Правильно':>9} {'Помилок':>7} "
        f"{'Пропусків':>9} {'Вигадок':>7} {'Спіймано':>8} {'Тихих':>5} "
        f"{'Рішення':>8} {'Токени':>7}"
    )
    print(header)
    print("-" * len(header))
    for var, s in stats.items():
        avg_tok = (
            round(sum(tokens_by_var[var]) / len(tokens_by_var[var]))
            if tokens_by_var[var]
            else 0
        )
        print(
            f"{var:<10} {s['files']:>6} {s['api_errors']:>9} "
            f"{s['правильно']:>9} {s['помилка']:>7} "
            f"{s['пропуск']:>9} {s['вигадка']:>7} {s['caught_by_rules']:>8} "
            f"{s['silent_errors']:>5} {s['decision_match']:>4}/{s['files']:<3} "
            f"{avg_tok:>7}"
        )

    print("\n=== Критичні поля ===")
    for field, (ok, total) in critical_stats.items():
        pct = (ok / total * 100) if total else 0.0
        print(f"  {field:<15}: {ok}/{total} ({pct:.1f}%)")

    print("\n=== Матриця рішень (очікувалося -> отримано) ===")
    for (exp_d, act_d), count in sorted(decision_matrix.items()):
        print(f"  {exp_d} -> {act_d}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Оцінювання якості ПР7")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit має бути додатним числом")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Обробити максимум N нових файлів за один запуск",
    )

    parser.add_argument(
        "--offline",
        type=Path,
        help="Порахувати метрики з готового JSON без виклику моделі",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Куди зберегти сирі результати прогону",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=5.0,
        help="Затримка між запитами до моделі (сек)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Повторно обробити незбережені файли, зберігши успішні результати з --out",
    )
    args = parser.parse_args()

    if args.delay < 0:
        parser.error("--delay не може бути від'ємним")

    expected_map = load_expected()
    if args.offline:
        records = json.loads(args.offline.read_text(encoding="utf-8"))
    else:
        records = run_live(args.out, delay=args.delay, resume=args.resume, limit=args.limit)

    if args.offline:
        records = json.loads(args.offline.read_text(encoding="utf-8"))
    else:
        records = run_live(
            args.out,
            delay=args.delay,
            resume=args.resume,
            limit=args.limit,
        )
    summarize(records, expected_map)


if __name__ == "__main__":
    main()