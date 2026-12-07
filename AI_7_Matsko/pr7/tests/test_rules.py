import unittest
from unittest.mock import patch

from app.extraction import decide
from app.rules import check


class CheckRulesTests(unittest.TestCase):
    def setUp(self):
        self.company = {
            "name": "ТОВ «Сузірʼя Рітейл»",
            "code": "44172914",
        }
        self.suppliers = [
            {
                "name": "ТОВ «Оріон Аудіо Дистрибуція»",
                "code": "38124779",
                "iban": "UA663510050000026004017723561",
                "vat_payer": True,
            },
            {
                "name": "ФОП Коваленко Ірина Петрівна",
                "code": "3128704592",
                "iban": "UA133220010000026007315204418",
                "vat_payer": False,
            },
        ]
        self.document = {
            "document_type": "invoice",
            "invoice_number": "1",
            "date": "2026-09-03",
            "valid_until": "2026-09-10",
            "supplier": {
                "name": "ТОВ «Оріон Аудіо Дистрибуція»",
                "code": "38124779",
                "iban": "UA663510050000026004017723561",
            },
            "buyer": {
                "name": "ТОВ «Сузірʼя Рітейл»",
                "code": "44172914",
            },
            "items": [
                {
                    "name": "Навушники",
                    "unit": "шт",
                    "quantity": "2",
                    "price": "12,50",
                    "amount": "25,00",
                }
            ],
            "total_without_vat": "25,00",
            "vat": "5,00",
            "total_due": "30,00",
            "unreadable_fields": [],
        }
        self.reference = patch(
            "app.rules.load_reference",
            return_value=(self.company, self.suppliers),
        )
        self.reference.start()
        self.addCleanup(self.reference.stop)

    def test_valid_historical_invoice_passes_as_auto(self):
        issues = check(self.document)
        self.assertEqual(issues, [])
        decision, _ = decide(self.document, issues)
        self.assertEqual(decision, "auto")

    def test_invalid_iban_edrpou_and_rnokpp_check_digits(self):
        self.document["supplier"]["iban"] = "UA663510050000026004017723562"
        self.document["supplier"]["code"] = "38124770"
        self.document["buyer"]["code"] = "44172915"
        issues = check(self.document)
        failures = {(issue.field, issue.rule) for issue in issues}
        self.assertIn(("supplier.iban", "iban_checksum"), failures)
        self.assertIn(("supplier.code", "edrpou_checksum"), failures)
        self.assertIn(("buyer.code", "edrpou_checksum"), failures)

        self.document["supplier"]["code"] = "3128704593"
        issues = check(self.document)
        self.assertIn(
            ("supplier.code", "rnokpp_checksum"),
            {(i.field, i.rule) for i in issues},
        )

    def test_edrpou_checksum_fallback_is_supported(self):
        self.document["buyer"]["code"] = "00000035"
        issues = check(self.document)
        self.assertNotIn(
            ("buyer.code", "edrpou_checksum"),
            {(issue.field, issue.rule) for issue in issues},
        )

    def test_invalid_comma_decimal_and_item_cell_path(self):
        self.document["total_without_vat"] = "25,00,00"
        self.document["items"][0]["amount"] = "26,00"
        issues = check(self.document)
        failures = {(issue.field, issue.rule) for issue in issues}
        self.assertIn(("total_without_vat", "number"), failures)
        self.assertIn(("items.0.amount", "arithmetic"), failures)

    def test_rounding_tolerance_allows_one_kopiyka(self):
        self.document["items"][0]["amount"] = "25,01"
        issues = check(self.document)
        self.assertNotIn(
            ("items.0.amount", "arithmetic"),
            {(i.field, i.rule) for i in issues},
        )

    def test_negative_amounts_and_nonpositive_quantity_fail(self):
        self.document["items"][0].update(
            quantity="0",
            price="-12.50",
            amount="-25.00",
        )
        self.document.update(
            total_without_vat="-25.00",
            vat="-5.00",
            total_due="-30.00",
        )

        failures = {(issue.field, issue.rule) for issue in check(self.document)}

        self.assertIn(("items.0.quantity", "range"), failures)
        self.assertIn(("items.0.price", "range"), failures)
        self.assertIn(("items.0.amount", "range"), failures)
        self.assertIn(("total_without_vat", "range"), failures)
        self.assertIn(("vat", "range"), failures)
        self.assertIn(("total_due", "range"), failures)

    def test_valid_until_before_invoice_date_fails(self):
        self.document["valid_until"] = "2026-09-01"
        issues = check(self.document)
        self.assertIn(
            ("valid_until", "date"),
            {(i.field, i.rule) for i in issues},
        )

    def test_empty_items_does_not_emit_false_arithmetic(self):
        self.document["items"] = []
        issues = check(self.document)
        failures = {(i.field, i.rule) for i in issues}
        self.assertIn(("items", "required"), failures)
        self.assertNotIn(("total_without_vat", "arithmetic"), failures)

    def test_other_document_type_is_rejected(self):
        self.document["document_type"] = "other"
        issues = check(self.document)
        decision, _ = decide(self.document, issues)
        self.assertEqual(decision, "reject")


if __name__ == "__main__":
    unittest.main()