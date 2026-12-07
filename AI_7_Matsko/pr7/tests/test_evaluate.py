import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluate import run_live
from app.llm import LLMError


class EvaluateResumeTests(unittest.TestCase):
    def test_resume_keeps_successes_and_retries_only_pending_samples(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            samples = root / "samples"
            clean = samples / "clean"
            clean.mkdir(parents=True)
            for name in ("cached.png", "retry-1.png", "retry-2.png"):
                (clean / name).write_bytes(b"image")

            out_path = root / "results.json"
            cached = {"file": "clean/cached.png", "status": "ok"}
            out_path.write_text(json.dumps([cached]), encoding="utf-8")
            result = SimpleNamespace(
                decision="auto",
                reasons=[],
                document={},
                issues=[],
                image={},
                model="test-model",
                elapsed=0.1,
                usage={},
                raw_response="{}",
            )

            with (
                patch("evaluate.SAMPLES_DIR", samples),
                patch("evaluate.extraction.process", return_value=result) as process,
                patch("evaluate.time.sleep") as sleep,
            ):
                records = run_live(out_path, delay=5, resume=True)

            self.assertEqual(process.call_count, 2)
            self.assertEqual(sleep.call_count, 1)
            self.assertEqual(sleep.call_args.args, (5,))
            self.assertEqual([record["file"] for record in records], [
                "clean/cached.png",
                "clean/retry-1.png",
                "clean/retry-2.png",
            ])
            self.assertTrue(all(record["status"] == "ok" for record in records))

    def test_resume_preserves_unprocessed_errors_if_interrupted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            samples = root / "samples"
            clean = samples / "clean"
            clean.mkdir(parents=True)
            for name in ("cached.png", "retry-1.png", "retry-2.png"):
                (clean / name).write_bytes(b"image")

            out_path = root / "results.json"
            initial_records = [
                {"file": "clean/cached.png", "status": "ok"},
                {"file": "clean/retry-1.png", "status": "error", "error": "503"},
                {"file": "clean/retry-2.png", "status": "error", "error": "503"},
            ]
            out_path.write_text(json.dumps(initial_records), encoding="utf-8")

            with (
                patch("evaluate.SAMPLES_DIR", samples),
                patch(
                    "evaluate.extraction.process",
                    side_effect=LLMError("unavailable"),
                ),
                patch("evaluate.time.sleep", side_effect=KeyboardInterrupt),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_live(out_path, delay=5, resume=True)

            saved_records = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved_records), 3)
            self.assertEqual(
                saved_records[-1],
                {"file": "clean/retry-2.png", "status": "error", "error": "503"},
            )


if __name__ == "__main__":
    unittest.main()
