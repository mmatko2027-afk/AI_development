"""Програмні правила: перевірка змісту вилучених даних.

Схема (`app/schema.py`) каже, що IBAN — рядок, а сума — число. Чи це
справжній IBAN і чи сходиться сума з позиціями, схема не знає. Це знає
документ: у рахунку багато надлишковості — контрольні розряди в кодах,
підсумки, що мають дорівнювати сумі рядків, ПДВ, що має дорівнювати
п'ятій частині. Модель, яка прочитала 8 замість 3, цю надлишковість
порушує, і код це бачить. Правила тут не знають ні про модель, ні про
веб-рівень: на вході — перевірений за схемою словник, на виході — перелік
знайдених проблем.

Набір правил задано (розділ 2 практичної роботи):

* IBAN: формат і контрольне число за ISO 13616 (залишок mod 97);
* код постачальника й покупця: 8 цифр ЄДРПОУ з контрольним розрядом
  або 10 цифр РНОКПП;
* арифметика: кількість × ціна = сума в кожному рядку; сума рядків =
  разом без ПДВ; ПДВ = 20 % (або нуль для неплатника); разом + ПДВ =
  до сплати — з допуском на округлення, який ви оберете й обґрунтуєте;
* дати: існують, не з майбутнього, строк дії не раніше дати рахунку;
* покупець — ваша компанія (`reference/company.json`);
* постачальник відомий, і IBAN збігається з довідником
  (`reference/suppliers.json`);
* обовʼязкові поля присутні.

Рішення — ваші: які правила дають помилку, а які — попередження; чи
перевіряти правило, якщо потрібного поля немає; як рахувати гроші, щоб
0,1 + 0,2 не дало 0,30000000000000004.
"""
import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"
MONEY_STEP = Decimal("0.01")
# Допуск 0.01 грн покриває похибку проміжного округлення до копійок
# у рядках або ПДВ, але гарантовано ловить суттєві помилки в сумах.
ROUNDING_TOLERANCE = Decimal("0.01")

CRITICAL_UNREADABLE_PREFIXES = (
    "supplier.code",
    "supplier.iban",
    "buyer.code",
    "total_without_vat",
    "vat",
    "total_due",
)


@dataclass
class Issue:
    """Проблема, знайдена правилом."""

    field: str
    rule: str
    message: str
    severity: str = "error"


def load_reference() -> tuple[dict, list[dict]]:
    """Прочитати реквізити своєї компанії й довідник постачальників."""
    company = json.loads(
        (REFERENCE_DIR / "company.json").read_text(encoding="utf-8")
    )
    suppliers = json.loads(
        (REFERENCE_DIR / "suppliers.json").read_text(encoding="utf-8")
    )
    return company, suppliers


def clean_text(value: str) -> str:
    text = str(value)
    text = text.replace("ʼ", "'").replace("’", "'").replace("`", "'")
    text = re.sub(r"[«»„“”\"]", '"', text)
    text = re.sub(r"[—–−]", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _compact(value: str) -> str:
    return re.sub(r"\s+", "", str(value))


def _money(value: Decimal) -> Decimal:
    """Округлити суму до копійок."""
    return value.quantize(MONEY_STEP, rounding=ROUND_HALF_UP)


def _close_enough(actual: Decimal, expected: Decimal) -> bool:
    return abs(actual - expected) <= ROUNDING_TOLERANCE


def _valid_iban(value: str) -> bool:
    iban = _compact(value).upper()
    if not re.fullmatch(r"UA[0-9]{27}", iban):
        return False
    rearranged = iban[4:] + iban[:4]
    remainder = 0
    for character in rearranged:
        if character.isalpha():
            expanded = str(ord(character) - ord("A") + 10)
        else:
            expanded = character
        for digit in expanded:
            remainder = (remainder * 10 + int(digit)) % 97
    return remainder == 1


def _valid_edrpou(value: str) -> bool:
    code = _compact(value)
    if not re.fullmatch(r"[0-9]{8}", code):
        return False
    weights = [1, 2, 3, 4, 5, 6, 7]
    if code[0] in "345":
        weights = [7, 1, 2, 3, 4, 5, 6]
    total = sum(
        weight * int(digit)
        for weight, digit in zip(weights, code[:7])
    )
    check_digit = total % 11
    if check_digit == 10:
        total = sum(
            (weight + 2) * int(digit)
            for weight, digit in zip(weights, code[:7])
        )
        check_digit = total % 11 % 10
    return int(code[-1]) == check_digit


def _valid_rnokpp(value: str) -> bool:
    """Перевірити 10-значний РНОКПП (ІПН) за контрольним розрядом."""
    code = _compact(value)
    if not re.fullmatch(r"[0-9]{10}", code):
        return False
    weights = [-1, 5, 7, 9, 4, 6, 10, 5, 7]
    total = sum(weight * int(digit) for weight, digit in zip(weights, code[:9]))
    check_digit = (total % 11) % 10
    return int(code[-1]) == check_digit


def _decimal(value: object) -> Decimal:
    if value is None or isinstance(value, bool):
        raise InvalidOperation
    text = str(value).strip()
    if not text:
        raise InvalidOperation
    normalized = re.sub(r"\s+", "", text).replace(",", ".")
    number = Decimal(normalized)
    if not number.is_finite():
        raise InvalidOperation
    return number


def _check_tax_code(code_value: str, field: str, label: str, issues: list[Issue]) -> None:
    compact_code = _compact(code_value)
    if re.fullmatch(r"[0-9]{8}", compact_code):
        if not _valid_edrpou(compact_code):
            issues.append(
                Issue(
                    field,
                    "edrpou_checksum",
                    f"Неправильний контрольний розряд ЄДРПОУ {label}.",
                )
            )
    elif re.fullmatch(r"[0-9]{10}", compact_code):
        if not _valid_rnokpp(compact_code):
            issues.append(
                Issue(
                    field,
                    "rnokpp_checksum",
                    f"Неправильний контрольний розряд РНОКПП {label}.",
                )
            )
    else:
        issues.append(
            Issue(
                field,
                "code_format",
                "Код має містити 8 цифр ЄДРПОУ або 10 цифр РНОКПП.",
            )
        )


def check(document: dict) -> list[Issue]:
    """Застосувати програмні правила до вилученого документа."""
    issues: list[Issue] = []
    company, suppliers = load_reference()

    if document.get("document_type") != "invoice":
        issues.append(
            Issue(
                "document_type",
                "document_type",
                "Документ не є рахунком на оплату.",
            )
        )
        return issues

    # Поля, які модель позначила як нечитабельні або непевні.
    reported_unreadable = set()
    for path in document.get("unreadable_fields") or []:
        path_str = str(path).strip()
        if not path_str:
            continue
        reported_unreadable.add(path_str)
        is_critical = path_str.startswith(CRITICAL_UNREADABLE_PREFIXES) or (
            path_str.startswith("items.")
            and any(path_str.endswith(s) for s in (".quantity", ".price", ".amount"))
        )
        issues.append(
            Issue(
                path_str,
                "unreadable",
                "Модель повідомила про низьку впевненість або нечитабельність поля.",
                severity="error" if is_critical else "warning",
            )
        )

    supplier = document.get("supplier") or {}
    buyer = document.get("buyer") or {}

    # Попередньо визначаємо постачальника, щоб коректно трактувати ПДВ неплатника.
    supplier_code = supplier.get("code")
    supplier_name = supplier.get("name")
    preliminary_supplier = None
    if supplier_code:
        for item in suppliers:
            if _compact(item["code"]) == _compact(supplier_code):
                preliminary_supplier = item
                break
    if preliminary_supplier is None and supplier_name:
        target_name = clean_text(supplier_name).lower()
        for item in suppliers:
            if clean_text(item["name"]).lower() == target_name:
                preliminary_supplier = item
                break

    non_vat_without_vat_line = (
        preliminary_supplier is not None
        and not preliminary_supplier["vat_payer"]
        and document.get("total_without_vat") is not None
        and document.get("total_due") is not None
    )

    # Обов'язкові поля верхнього рівня.
    required_fields = [
        "invoice_number",
        "date",
        "supplier",
        "buyer",
        "items",
        "total_without_vat",
        "vat",
        "total_due",
    ]
    for field in required_fields:
        if field == "vat" and non_vat_without_vat_line:
            continue
        if field in reported_unreadable:
            continue
        value = document.get(field)
        if value is None or value == "" or value == [] or value == {}:
            issues.append(
                Issue(
                    field,
                    "required",
                    "Обов'язкове поле відсутнє.",
                )
            )

    for field in ("name", "code", "iban"):
        path = f"supplier.{field}"
        if path in reported_unreadable:
            continue
        value = supplier.get(field)
        if value is None or not str(value).strip():
            issues.append(
                Issue(
                    path,
                    "required",
                    "Обов'язкове поле постачальника відсутнє.",
                )
            )

    for field in ("name", "code"):
        path = f"buyer.{field}"
        if path in reported_unreadable:
            continue
        value = buyer.get(field)
        if value is None or not str(value).strip():
            issues.append(
                Issue(
                    path,
                    "required",
                    "Обов'язкове поле покупця відсутнє.",
                )
            )

    for field in ("name", "code", "iban"):
        path = f"supplier.{field}"
        if path in reported_unreadable:
            continue
        value = supplier.get(field)
        if value is None or not str(value).strip():
            issues.append(
                Issue(
                    path,
                    "required",
                    "Обов'язкове поле постачальника відсутнє.",
                )
            )

    for field in ("name", "code"):
        path = f"buyer.{field}"
        if path in reported_unreadable:
            continue
        value = buyer.get(field)
        if value is None or not str(value).strip():
            issues.append(
                Issue(
                    path,
                    "required",
                    "Обов'язкове поле покупця відсутнє.",
                )
            )

    # Перевірка дат: існування, не з майбутнього, valid_until >= date.
    invoice_date = None
    date_value = document.get("date")
    if date_value:
        try:
            invoice_date = date.fromisoformat(str(date_value))
            if invoice_date > date.today():
                issues.append(
                    Issue(
                        "date",
                        "date",
                        "Дата рахунку знаходиться в майбутньому.",
                    )
                )
        except (ValueError, TypeError):
            issues.append(
                Issue(
                    "date",
                    "date",
                    "Неправильна або неіснуюча дата рахунку.",
                )
            )

    valid_until = document.get("valid_until")
    if valid_until:
        try:
            valid_date = date.fromisoformat(str(valid_until))
            if invoice_date is not None and valid_date < invoice_date:
                issues.append(
                    Issue(
                        "valid_until",
                        "date",
                        "Строк дії не може бути раніше дати рахунку.",
                    )
                )
        except (ValueError, TypeError):
            issues.append(
                Issue(
                    "valid_until",
                    "date",
                    "Неправильна або неіснуюча дата строку дії.",
                )
            )

    # Перевірка покупця.
    buyer_code = buyer.get("code")
    if buyer_code:
        _check_tax_code(buyer_code, "buyer.code", "покупця", issues)
        if _compact(buyer_code) != _compact(company["code"]):
            issues.append(
                Issue(
                    "buyer.code",
                    "buyer",
                    "Код покупця не відповідає нашій компанії.",
                )
            )

    if buyer.get("name"):
        if clean_text(buyer["name"]).lower() != clean_text(company["name"]).lower():
            issues.append(
                Issue(
                    "buyer.name",
                    "buyer",
                    "Назва покупця не відповідає нашій компанії.",
                )
            )

    # Перевірка коду та IBAN постачальника.
    supplier_name = supplier.get("name")
    supplier_code = supplier.get("code")
    supplier_iban = supplier.get("iban")

    if supplier_code:
        _check_tax_code(supplier_code, "supplier.code", "постачальника", issues)

    if supplier_iban:
        compact_iban = _compact(supplier_iban).upper()
        if not re.fullmatch(r"UA[0-9]{27}", compact_iban):
            issues.append(
                Issue(
                    "supplier.iban",
                    "iban_format",
                    "IBAN має містити UA та 27 цифр.",
                )
            )
        elif not _valid_iban(compact_iban):
            issues.append(
                Issue(
                    "supplier.iban",
                    "iban_checksum",
                    "Контрольна сума IBAN неправильна.",
                )
            )

    # Пошук постачальника в довіднику (пріоритет за кодом, потім за назвою).
    found_supplier = None
    if supplier_code:
        for item in suppliers:
            if _compact(item["code"]) == _compact(supplier_code):
                found_supplier = item
                break
    if found_supplier is None and supplier_name:
        target_name = clean_text(supplier_name).lower()
        for item in suppliers:
            if clean_text(item["name"]).lower() == target_name:
                found_supplier = item
                break

    if supplier_name or supplier_code:
        if found_supplier is None:
            issues.append(
                Issue(
                    "supplier",
                    "supplier",
                    "Постачальника немає у довіднику.",
                )
            )
        else:
            if supplier_name and (
                clean_text(supplier_name).lower()
                != clean_text(found_supplier["name"]).lower()
            ):
                issues.append(
                    Issue(
                        "supplier.name",
                        "supplier_name",
                        "Назва постачальника не відповідає довіднику.",
                    )
                )
            if supplier_code and (
                _compact(supplier_code) != _compact(found_supplier["code"])
            ):
                issues.append(
                    Issue(
                        "supplier.code",
                        "supplier_code",
                        "Код постачальника не відповідає довіднику.",
                    )
                )
            if supplier_iban:
                iban1 = _compact(supplier_iban).upper()
                iban2 = _compact(found_supplier["iban"]).upper()
                if iban1 != iban2:
                    issues.append(
                        Issue(
                            "supplier.iban",
                            "iban_registry",
                            "IBAN постачальника не відповідає довіднику.",
                        )
                    )

    # Перевірка позицій рахунку.
    items = document.get("items") or []
    total_items = Decimal("0")
    items_valid = len(items) > 0

    for number, item in enumerate(items):
        if not (item.get("name") or "").strip():
            issues.append(
                Issue(
                    f"items.{number}.name",
                    "required",
                    "Відсутнє найменування позиції.",
                )
            )
        if not (item.get("unit") or "").strip():
            issues.append(
                Issue(
                    f"items.{number}.unit",
                    "required",
                    "Відсутня одиниця виміру позиції.",
                    severity="warning",
                )
            )

        parsed: dict[str, Decimal] = {}
        row_valid = True
        for col in ("quantity", "price", "amount"):
            raw_val = item.get(col)
            if raw_val is None or not str(raw_val).strip():
                row_valid = False
                items_valid = False
                issues.append(
                    Issue(
                        f"items.{number}.{col}",
                        "required",
                        f"Відсутнє значення ({col}).",
                    )
                )
                continue
            try:
                parsed[col] = _decimal(raw_val)
            except (InvalidOperation, TypeError, ValueError):
                row_valid = False
                items_valid = False
                issues.append(
                    Issue(
                        f"items.{number}.{col}",
                        "number",
                        f"Некоректне числове значення ({col}).",
                    )
                )

        if row_valid:
            if parsed["quantity"] <= 0:
                issues.append(
                    Issue(
                        f"items.{number}.quantity",
                        "range",
                        "Кількість має бути більшою за нуль.",
                    )
                )
            for col in ("price", "amount"):
                if parsed[col] < 0:
                    issues.append(
                        Issue(
                            f"items.{number}.{col}",
                            "range",
                            "Сума або ціна не може бути від'ємною.",
                        )
                    )
            calculated = _money(parsed["quantity"] * parsed["price"])
            row_amount = _money(parsed["amount"])
            if not _close_enough(calculated, row_amount):
                issues.append(
                    Issue(
                        f"items.{number}.amount",
                        "arithmetic",
                        f"Кількість × ціна ({calculated}) не дорівнює сумі ({row_amount}).",
                    )
                )
            total_items += row_amount

    # Перевірка підсумків.
    total_without_vat = None
    total_value = document.get("total_without_vat")
    if total_value is not None and str(total_value).strip() != "":
        try:
            total_without_vat = _decimal(total_value)
        except (InvalidOperation, TypeError, ValueError):
            issues.append(
                Issue(
                    "total_without_vat",
                    "number",
                    "Неправильне числове значення суми без ПДВ.",
                )
            )

    if items_valid and total_without_vat is not None:
        if not _close_enough(_money(total_items), _money(total_without_vat)):
            issues.append(
                Issue(
                    "total_without_vat",
                    "arithmetic",
                    "Сума позицій не дорівнює сумі без ПДВ.",
                )
            )

    vat = None
    vat_value = document.get("vat")
    if vat_value is not None and str(vat_value).strip() != "":
        try:
            vat = _decimal(vat_value)
        except (InvalidOperation, TypeError, ValueError):
            issues.append(
                Issue(
                    "vat",
                    "number",
                    "Неправильне числове значення ПДВ.",
                )
            )

    if (
        found_supplier is not None
        and total_without_vat is not None
        and vat is not None
    ):
        expected_vat = (
            _money(total_without_vat * Decimal("0.20"))
            if found_supplier["vat_payer"]
            else Decimal("0.00")
        )
        if not _close_enough(_money(vat), expected_vat):
            issues.append(
                Issue(
                    "vat",
                    "vat",
                    "Неправильно розрахований ПДВ.",
                )
            )

    total_due = None
    total_due_value = document.get("total_due")
    if total_due_value is not None and str(total_due_value).strip() != "":
        try:
            total_due = _decimal(total_due_value)
        except (InvalidOperation, TypeError, ValueError):
            issues.append(
                Issue(
                    "total_due",
                    "number",
                    "Неправильне числове значення суми до сплати.",
                )
            )

    for field_name, val in (
        ("total_without_vat", total_without_vat),
        ("vat", vat),
        ("total_due", total_due),
    ):
        if val is not None and val < 0:
            issues.append(
                Issue(
                    field_name,
                    "range",
                    "Підсумкова сума не може бути від'ємною.",
                )
            )

    for field_name, val in (
        ("total_without_vat", total_without_vat),
        ("vat", vat),
        ("total_due", total_due),
    ):
        if val is not None and val < 0:
            issues.append(
                Issue(
                    field_name,
                    "range",
                    "Підсумкова сума не може бути від'ємною.",
                )
            )

    if (
        total_due is not None
        and total_without_vat is not None
        and vat is not None
    ):
        expected_total = _money(total_without_vat + vat)
        if not _close_enough(_money(total_due), expected_total):
            issues.append(
                Issue(
                    "total_due",
                    "arithmetic",
                    "Сума без ПДВ + ПДВ не дорівнює сумі до сплати.",
                )
            )

    return issues