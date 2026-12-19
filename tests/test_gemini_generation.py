import os
import json
import tempfile
import unittest
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import retrieve


class InteractionsAPIError(Exception):
    def __init__(self, status_code, message="provider details"):
        self.status_code = status_code
        self.data = SimpleNamespace(
            error=SimpleNamespace(message=message, details=[])
        )
        super().__init__(message)


class StreamEventType(Enum):
    STEP_DELTA = "step.delta"
    TEXT = "text"


class GeminiGenerationTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "source": "notes.txt",
                "chunk_id": 7,
                "text": "The project launches in May.",
            }
        ]
        self.environment = patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "test-key",
                "GEMINI_MODEL": "test-model",
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def make_client(self, response):
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        client.interactions = SimpleNamespace(create=Mock(return_value=response))
        return client

    def test_generate_answer_sends_question_and_retrieved_excerpt(self):
        client = self.make_client(SimpleNamespace(output_text="May launch"))

        with patch.object(retrieve.genai, "Client", return_value=client) as factory:
            answer = retrieve.generate_answer(
                "When does it launch?",
                self.chunks,
            )

        self.assertEqual(answer, "May launch")
        factory.assert_called_once_with(api_key="test-key")
        request = client.interactions.create.call_args.kwargs
        self.assertEqual(request["model"], "test-model")
        self.assertIn("When does it launch?", request["input"])
        self.assertIn("The project launches in May.", request["input"])
        self.assertFalse(request["store"])
        self.assertEqual(request["generation_config"]["temperature"], 0.2)
        self.assertEqual(request["generation_config"]["max_output_tokens"], 1024)
        self.assertEqual(request["generation_config"]["thinking_level"], "low")

    def test_detailed_generation_has_a_larger_output_budget(self):
        client = self.make_client(SimpleNamespace(output_text="Detailed answer"))

        with patch.object(retrieve.genai, "Client", return_value=client):
            retrieve.generate_answer("Explain in detail", self.chunks, detailed=True)

        request = client.interactions.create.call_args.kwargs
        self.assertEqual(request["generation_config"]["max_output_tokens"], 2048)

    def test_retrieval_includes_the_best_relevant_chunk_from_each_document(self):
        chunks = [
            {"document_id": "pdf-a", "source": "a.pdf", "chunk_id": 1, "text": "A1"},
            {"document_id": "pdf-a", "source": "a.pdf", "chunk_id": 2, "text": "A2"},
            {"document_id": "pdf-a", "source": "a.pdf", "chunk_id": 3, "text": "A3"},
            {"document_id": "pdf-b", "source": "b.pdf", "chunk_id": 4, "text": "B1"},
            {"document_id": "pdf-c", "source": "c.pdf", "chunk_id": 5, "text": "C1"},
        ]
        scores = [0.95, 0.90, 0.85, 0.80, 0.75]
        embeddings = np.zeros((len(chunks), 384), dtype=np.float32)
        embeddings[:, 0] = scores

        class QueryModel:
            def encode(self, texts, **kwargs):
                return np.eye(1, 384, dtype=np.float32)

        with tempfile.TemporaryDirectory() as temp_dir:
            index = Path(temp_dir)
            (index / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
            np.save(index / "embeddings.npy", embeddings)

            limited = retrieve.retrieve_chunks(
                "query", QueryModel(), data_directory=index, top_k=3
            )
            across_documents = retrieve.retrieve_chunks(
                "query", QueryModel(), data_directory=index, top_k=3,
                per_document=True,
            )

        self.assertEqual({chunk["source"] for chunk in limited}, {"a.pdf"})
        self.assertEqual(
            {chunk["source"] for chunk in across_documents},
            {"a.pdf", "b.pdf", "c.pdf"},
        )

    def test_incomplete_interaction_is_reported_as_provider_failure(self):
        response = SimpleNamespace(
            output_text="",
            errors=[],
            steps=[],
            status="incomplete",
            usage=SimpleNamespace(total_output_tokens=1024, total_thought_tokens=1024),
        )
        client = self.make_client(response)

        with patch.object(retrieve.genai, "Client", return_value=client):
            with self.assertRaises(retrieve.GeminiRequestError) as raised:
                retrieve.generate_answer("Question?", self.chunks)

        self.assertEqual(raised.exception.status_code, 502)
        self.assertEqual(raised.exception.reason, "incomplete_response")

    def test_stream_yields_only_text_deltas(self):
        events = [
            SimpleNamespace(event_type="interaction.start", delta=None),
            SimpleNamespace(
                event_type=StreamEventType.STEP_DELTA,
                delta=SimpleNamespace(
                    type=StreamEventType.TEXT,
                    text="The project ",
                ),
            ),
            SimpleNamespace(
                event_type=StreamEventType.STEP_DELTA,
                delta=SimpleNamespace(
                    type=StreamEventType.TEXT,
                    text="launches in May.",
                ),
            ),
        ]
        client = self.make_client(events)

        with patch.object(retrieve.genai, "Client", return_value=client):
            tokens = list(
                retrieve.iter_answer_tokens(
                    retrieve.open_answer_stream(
                        "When does it launch?",
                        self.chunks,
                    )
                )
            )

        self.assertEqual(tokens, ["The project ", "launches in May."])
        self.assertTrue(client.interactions.create.call_args.kwargs["stream"])
        self.assertFalse(client.interactions.create.call_args.kwargs["store"])

    def test_invalid_api_key_is_wrapped_without_exposing_provider_response(self):
        client = self.make_client(None)
        client.interactions.create.side_effect = InteractionsAPIError(
            400,
            "API key not valid. Please pass a valid API key.",
        )

        with patch.object(retrieve.genai, "Client", return_value=client):
            with self.assertRaises(retrieve.GeminiRequestError) as raised:
                retrieve.generate_answer("Question?", self.chunks)

        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.reason, "invalid_api_key")
        self.assertNotIn("API key not valid", str(raised.exception))

    def test_quota_status_from_interactions_api_is_preserved(self):
        client = self.make_client(None)
        client.interactions.create.side_effect = InteractionsAPIError(429)

        with patch.object(retrieve.genai, "Client", return_value=client):
            with self.assertRaises(retrieve.GeminiRequestError) as raised:
                retrieve.generate_answer("Question?", self.chunks)

        self.assertEqual(raised.exception.status_code, 429)

    def test_missing_api_key_fails_before_client_creation(self):
        client = self.make_client(None)

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with patch.object(retrieve.genai, "Client", return_value=client) as factory:
                with self.assertRaises(retrieve.GeminiConfigurationError):
                    retrieve.generate_answer("Question?", self.chunks)

        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
