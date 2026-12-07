import unittest

from app.schema import validate


class SchemaValidationTests(unittest.TestCase):
    def test_numeric_fields_normalize_decimal_commas_and_spaces(self):
        document = validate(
            '{"document_type":"invoice","total_due":"1 234,50",'
            '"items":[{"quantity":"2","price":"617,25","amount":"1234,50"}]}'
        )

        self.assertEqual(document["total_due"], "1234.50")
        self.assertEqual(document["items"][0]["price"], "617.25")

    def test_numeric_fields_reject_malformed_values(self):
        with self.assertRaisesRegex(ValueError, "не відповідає схемі"):
            validate('{"document_type":"invoice","vat":"12,50,00"}')

    def test_numeric_fields_reject_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, "не відповідає схемі"):
            validate('{"document_type":"invoice","vat":"NaN"}')


if __name__ == "__main__":
    unittest.main()
