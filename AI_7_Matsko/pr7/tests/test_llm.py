import unittest
from unittest.mock import Mock, patch

import openai

from app import llm
from app.images import PreparedImage


class FakeAPIStatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class LLMErrorHandlingTests(unittest.TestCase):
    def setUp(self):
        self.image = PreparedImage(
            data=b"image",
            mime="image/jpeg",
            original={},
            sent={},
        )

    def test_client_retries_transient_provider_errors(self):
        with (
            patch.object(llm, "_client", None),
            patch.object(llm, "API_KEY", "test-key"),
            patch.object(llm, "BASE_URL", "https://example.test/v1/"),
            patch.object(llm, "MODEL", "test-model"),
            patch.object(llm, "OpenAI") as openai_client,
        ):
            llm.get_client()

        self.assertEqual(openai_client.call_args.kwargs["max_retries"], 3)

    def test_not_found_explains_which_configuration_to_check(self):
        client = Mock()
        client.chat.completions.create.side_effect = FakeAPIStatusError(404)
        with (
            patch.object(llm, "_client", client),
            patch.object(llm, "build_messages", return_value=[]),
            patch.object(openai, "APIStatusError", FakeAPIStatusError),
        ):
            with self.assertRaises(llm.LLMError) as raised:
                llm.extract(self.image)

        self.assertIn("LLM_BASE_URL", str(raised.exception))
        self.assertIn("LLM_MODEL", str(raised.exception))

    def test_unavailable_service_reports_retries_were_attempted(self):
        client = Mock()
        client.chat.completions.create.side_effect = FakeAPIStatusError(503)
        with (
            patch.object(llm, "_client", client),
            patch.object(llm, "build_messages", return_value=[]),
            patch.object(openai, "APIStatusError", FakeAPIStatusError),
        ):
            with self.assertRaises(llm.LLMError) as raised:
                llm.extract(self.image)

        self.assertIn("повторних спроб", str(raised.exception))
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
