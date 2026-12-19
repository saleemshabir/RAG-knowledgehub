
import json
import logging
import os
from pathlib import Path

import numpy as np
from google import genai
from dotenv import load_dotenv


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIRECTORY = PROJECT_ROOT

# Load local backend settings when these helpers run outside the API process.
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

TOP_K = 3
SIMILARITY_THRESHOLD = 0.20
logger = logging.getLogger(__name__)


class GeminiConfigurationError(RuntimeError):
    """Raised when required Gemini settings are missing."""


class GeminiRequestError(RuntimeError):
    """Raised when the Gemini API rejects or cannot process a request."""

    def __init__(self, status_code=None, reason=None):
        self.status_code = status_code
        self.reason = reason
        super().__init__("Gemini API request failed.")


def _gemini_settings():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiConfigurationError(
            "Gemini is not configured. Set GEMINI_API_KEY on the backend."
        )

    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    if not model:
        raise GeminiConfigurationError(
            "Gemini is not configured. Set GEMINI_MODEL to a valid model name."
        )

    return api_key, model


def _raise_gemini_request_error(error):
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(error, "code", None)
    if status_code is None and "Timeout" in type(error).__name__:
        status_code = 504
    try:
        status_code = int(status_code)
    except (TypeError, ValueError):
        status_code = None

    provider_error = getattr(getattr(error, "data", None), "error", None)
    provider_message = (
        getattr(provider_error, "message", None)
        or getattr(error, "message", None)
        or ""
    )
    provider_details = getattr(provider_error, "details", None)
    diagnostic = f"{provider_message} {provider_details or ''}".casefold()
    reason = None
    if "api_key_invalid" in diagnostic or (
        "api key" in diagnostic
        and any(term in diagnostic for term in ("invalid", "not valid"))
    ):
        reason = "invalid_api_key"

    raise GeminiRequestError(status_code, reason) from error


def load_index(data_directory=None):
    """
    Load chunks and their embeddings from the specified index folder.
    """

    index_directory = Path(data_directory or DEFAULT_DATA_DIRECTORY)

    chunks_path = index_directory / "chunks.json"
    embeddings_path = index_directory / "embeddings.npy"

    if not chunks_path.exists() or not embeddings_path.exists():
        return [], np.empty((0, 384), dtype=np.float32)

    with chunks_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load(embeddings_path, allow_pickle=False)

    if not isinstance(chunks, list):
        raise ValueError("chunks.json must contain a list.")

    if embeddings.ndim != 2:
        raise ValueError("embeddings.npy must contain a 2D matrix.")

    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            "The number of chunks does not match the number of embeddings."
        )

    if embeddings.shape[1] != 384:
        raise ValueError(
            "Embedding dimensions do not match all-MiniLM-L6-v2."
        )

    return chunks, embeddings


def retrieve_chunks(
    query_text,
    model,
    data_directory=None,
    include_scores=False,
    verbose=False,
    top_k=None,
    per_document=False,
):
    """
    Retrieve the most relevant document chunks.

    When include_scores=True, returns:
        [(chunk_dictionary, similarity_score), ...]

    Otherwise, returns:
        [chunk_dictionary, ...]
    """

    query_text = query_text.strip()

    if not query_text:
        return []

    chunks, embeddings = load_index(data_directory)

    if not chunks:
        return []

    query_embedding = model.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32,
    )[0]

    if query_embedding.shape[0] != embeddings.shape[1]:
        raise ValueError(
            "Query embedding dimensions do not match the document index."
        )

    # Embeddings are normalized, so dot product gives cosine similarity.
    similarities = embeddings @ query_embedding

    ranked_indices = np.argsort(similarities)[::-1]

    ranked_results = []
    for index in ranked_indices:
        score = float(similarities[index])

        if score < SIMILARITY_THRESHOLD:
            break

        chunk = chunks[int(index)]
        ranked_results.append((chunk, score))

    if per_document:
        # Reserve the strongest relevant chunk from every uploaded document
        # before filling the usual top-k with additional high-scoring chunks.
        best_by_document = {}
        for chunk, score in ranked_results:
            document_key = chunk.get("document_id") or chunk.get("source")
            best_by_document.setdefault(document_key, (chunk, score))

        selected = list(best_by_document.values())
        selected_ids = {id(chunk) for chunk, _score in selected}
        result_limit = max(top_k or TOP_K, len(selected))
        for chunk, score in ranked_results:
            if id(chunk) in selected_ids:
                continue
            selected.append((chunk, score))
            if len(selected) >= result_limit:
                break
        results = sorted(selected, key=lambda result: result[1], reverse=True)
    else:
        results = ranked_results[: (top_k or TOP_K)]

    if not include_scores:
        results = [chunk for chunk, _score in results]

    if verbose:
        for chunk, score in (
            results if include_scores
            else [(item, 0.0) for item in results]
        ):
            print(
                f"Score: {score:.4f} | "
                f"Source: {chunk.get('source', 'Unknown')} | "
                f"Chunk: {chunk.get('chunk_id', 'Unknown')}"
            )

    return results


def build_prompt(question, relevant_chunks, detailed=False):
    """
    Build a prompt using only the retrieved document content.
    """

    context_parts = []

    for index, chunk in enumerate(relevant_chunks, start=1):
        source = chunk.get("source", "Unknown document")
        chunk_id = chunk.get("chunk_id", "Unknown")
        content = chunk.get("text", "")

        context_parts.append(
            f"[Source {index}: {source}, Chunk {chunk_id}]\n{content}"
        )

    context = "\n\n".join(context_parts)

    answer_instruction = (
        "Write a thorough, user-friendly explanation. Start with a direct answer, "
        "then organize useful details under clear headings. Include relevant "
        "background, how it works, practical uses, advantages, disadvantages or "
        "limitations, and examples when those details are supported by the "
        "document context. Connect related points found across the supplied "
        "chunks. If the document gives only limited information, explain what it "
        "does say and identify which requested aspects it does not cover. Do not "
        "pad the answer or add outside facts."
        if detailed
        else "Give a clear and concise answer."
    )

    return f"""
You are the AI assistant for KnowledgeHub.

Answer the user's question using the supplied document context as your source.

Rules:
1. Keep factual claims grounded in the context; do not fill gaps with outside knowledge.
2. If the answer or a requested detail is not available in the context, say so clearly.
3. Mention the relevant source document when appropriate.
4. Keep the answer accurate and easy to understand.
5. {answer_instruction}

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
""".strip()


def _generation_config(detailed=False):
    return {
        "temperature": 0.2,
        # Gemini counts thinking tokens against max_output_tokens. A 256-token
        # ceiling can be exhausted before it emits any answer text.
        "max_output_tokens": 2048 if detailed else 1024,
        "thinking_level": "low",
    }


def generate_answer(question, relevant_chunks, detailed=False):
    """
    Generate a complete answer using the Gemini API.
    """

    if not relevant_chunks:
        return "This information is not provided in the uploaded documents."

    api_key, model = _gemini_settings()
    prompt = build_prompt(question, relevant_chunks, detailed=detailed)

    try:
        with genai.Client(api_key=api_key) as client:
            response = client.interactions.create(
                model=model,
                input=prompt,
                store=False,
                generation_config=_generation_config(detailed),
            )
    except Exception as error:
        _raise_gemini_request_error(error)

    answer_text = getattr(response, "output_text", None)
    answer = answer_text.strip() if isinstance(answer_text, str) else ""

    if not answer:
        errors = getattr(response, "errors", None) or []
        if errors:
            for provider_error in errors:
                message = getattr(provider_error, "message", "") or ""
                code = getattr(provider_error, "code", None)
                logger.error(
                    "Gemini interaction returned an error (code=%s): %s",
                    code or "unknown",
                    message or "No error message provided.",
                )
                diagnostic = f"{code or ''} {message}".casefold()
                if "api_key_invalid" in diagnostic or (
                    "api key" in diagnostic
                    and any(term in diagnostic for term in ("invalid", "not valid"))
                ):
                    raise GeminiRequestError(401, "invalid_api_key")
                if "quota" in diagnostic or "rate limit" in diagnostic:
                    raise GeminiRequestError(429, "quota_exceeded")
            raise GeminiRequestError(400, "provider_rejected_request")

        steps = getattr(response, "steps", None) or []
        usage = getattr(response, "usage", None)
        logger.error(
            "Gemini interaction completed without text "
            "(status=%s, step_types=%s, output_tokens=%s, thought_tokens=%s)",
            getattr(response, "status", None) or "unknown",
            [getattr(step, "type", "unknown") for step in steps],
            getattr(usage, "total_output_tokens", None),
            getattr(usage, "total_thought_tokens", None),
        )
        if str(getattr(response, "status", "")).casefold() == "incomplete":
            raise GeminiRequestError(502, "incomplete_response")
        raise ValueError("Gemini returned an empty answer.")

    return answer


def open_answer_stream(question, relevant_chunks, detailed=False):
    """
    Open a streaming Gemini response.
    """

    api_key, model = _gemini_settings()
    prompt = build_prompt(question, relevant_chunks, detailed=detailed)

    def field(value, name):
        if isinstance(value, dict):
            return value.get(name)
        return getattr(value, name, None)

    def stream_tokens():
        try:
            with genai.Client(api_key=api_key) as client:
                stream = client.interactions.create(
                    model=model,
                    input=prompt,
                    store=False,
                    generation_config=_generation_config(detailed),
                    stream=True,
                )
                emitted_text = False
                for event in stream:
                    event_type = field(event, "event_type")
                    if getattr(event_type, "value", event_type) != "step.delta":
                        if getattr(event_type, "value", event_type) == "error":
                            raise GeminiRequestError(status_code=400)
                        if getattr(event_type, "value", event_type) == "interaction.completed":
                            interaction = field(event, "interaction")
                            final_text = field(interaction, "output_text")
                            if not emitted_text and isinstance(final_text, str) and final_text.strip():
                                emitted_text = True
                                yield final_text.strip()
                        continue
                    delta = field(event, "delta")
                    delta_type = field(delta, "type")
                    if getattr(delta_type, "value", delta_type) == "text":
                        token = field(delta, "text")
                        if token:
                            emitted_text = True
                            yield token
        except Exception as error:
            _raise_gemini_request_error(error)

    return stream_tokens()


def iter_answer_tokens(response):
    """
    Yield text tokens from a Gemini response stream.
    """
    yield from response


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("KnowledgeHub document retrieval")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nAsk a question: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        results = retrieve_chunks(
            question,
            model,
            data_directory=DEFAULT_DATA_DIRECTORY,
            verbose=True,
        )

        if not results:
            print("No relevant document chunks found.")
            continue

        print("\nRetrieved chunks:")

        for chunk in results:
            print(f"\nSource: {chunk.get('source', 'Unknown')}")
            print(chunk.get("text", ""))
