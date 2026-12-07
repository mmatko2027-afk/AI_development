"""Контракт відповіді моделі: які поля вона має повернути й як це
перевіряється.

Окремий модуль, як у ПР4 і ПР6: схема — домовленість між моделлю та
рештою застосунку, і від провайдера вона не залежить. `app/rules.py` і
`app/extraction.py` працюють лише з тим, що пройшло перевірку тут.

Набір полів задано (розділ 2 практичної роботи):

* тип документа — рахунок на оплату чи інший документ;
* номер рахунку, дата, строк дії (якщо є);
* постачальник: назва, код (ЄДРПОУ або РНОКПП), IBAN;
* покупець: назва, код;
* позиції: найменування, одиниця, кількість, ціна, сума;
* разом без ПДВ, ПДВ, усього до сплати.

Рішення — ваші:

* як назвати поля й що з них обовʼязкове в схемі;
* у якому вигляді повертати дату, суму, IBAN — як надруковано чи
  нормалізовано, і хто нормалізує: модель чи ваш код;
* як модель позначає значення, якого в документі немає, і значення,
  яке є, але не читається, — і чи це одне й те саме;
* чи просити від моделі щось понад задані поля (упевненість, фрагмент
  тексту, з якого взято значення) — і чи буде кому цим скористатися.

Описати схему можна JSON Schema вручну або pydantic-моделлю.
"""
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

import re

NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")

def _normalize_number(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Числове поле не може бути булевим значенням.")
    text = str(value).strip()
    if not text:
        return None
    normalized = re.sub(r"\s+", "", text).replace(",", ".")
    if not NUMBER_RE.fullmatch(normalized):
        raise ValueError(f"Очікується десяткове число, отримано: {value!r}")
    try:
        number = Decimal(normalized)
    except InvalidOperation as exc:
        raise ValueError(f"Очікується число, отримано: {value!r}") from exc
    if not number.is_finite():
        raise ValueError(f"Числове значення не є скінченним: {value!r}")
    return normalized


def _validate_date_format(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not DATE_RE.fullmatch(text):
        raise ValueError(f"Дата має бути у форматі YYYY-MM-DD, отримано: {value!r}")
    return text


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class Supplier(BaseModel):
    name: str | None = None
    code: str | None = None
    iban: str | None = None


class Buyer(BaseModel):
    name: str | None = None
    code: str | None = None


class Item(BaseModel):
    name: str | None = None
    unit: str | None = None
    quantity: str | None = None
    price: str | None = None
    amount: str | None = None

    @field_validator("quantity", "price", "amount", mode="before")
    @classmethod
    def check_numeric_fields(cls, value: Any) -> str | None:
        return _normalize_number(value)


class Invoice(BaseModel):
    document_type: Literal["invoice", "other"]
    invoice_number: str | None = None
    date: str | None = None
    valid_until: str | None = None
    supplier: Supplier | None = None
    buyer: Buyer | None = None
    items: list[Item] = Field(default_factory=list)
    total_without_vat: str | None = None
    vat: str | None = None
    total_due: str | None = None
    unreadable_fields: list[str] = Field(default_factory=list)

    @field_validator("date", "valid_until", mode="before")
    @classmethod
    def check_date_fields(cls, value: Any) -> str | None:
        return _validate_date_format(value)

    @field_validator("total_without_vat", "vat", "total_due", mode="before")
    @classmethod
    def check_total_fields(cls, value: Any) -> str | None:
        return _normalize_number(value)

    @field_validator("unreadable_fields", mode="before")
    @classmethod
    def check_unreadable_fields(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("unreadable_fields має бути списком рядків.")
        return [str(v).strip() for v in value if str(v).strip()]


def output_schema() -> dict:
    """Повернути JSON Schema відповіді моделі."""
    return Invoice.model_json_schema()


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі й повернути нормалізований словник."""
    cleaned = _strip_code_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("Відповідь моделі не є правильним JSON.") from exc

    if not isinstance(data, dict):
        raise ValueError("Відповідь моделі має бути JSON-об'єктом.")

    try:
        invoice = Invoice.model_validate(data)
    except ValidationError as exc:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first_err.get("loc", ()))
        msg = first_err.get("msg", str(exc))
        detail = f"{loc}: {msg}" if loc else msg
        raise ValueError(f"Відповідь не відповідає схемі ({detail}).") from exc

    return invoice.model_dump()