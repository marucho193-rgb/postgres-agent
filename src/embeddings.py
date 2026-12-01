import time
import numpy as np
from google import genai
from google.genai import types
from google.genai.errors import APIError
from src.config import settings

_client = genai.Client(api_key=settings.gemini_api_key)


def _normalize_l2(vec: list[float]) -> list[float]:
    """Normaliza el vector a norma 1 (buena práctica al usar MRL < 3072 dims)."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr.tolist()


def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    max_retries: int = 6,
) -> list[list[float]]:
    """
    Genera embeddings para una lista de textos con reintentos exponenciales
    ante límites de cuota (HTTP 429 / RESOURCE_EXHAUSTED).
    """
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = _client.models.embed_content(
                model=settings.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=settings.embedding_dim,
                ),
            )
            return [_normalize_l2(e.values) for e in response.embeddings]
        except APIError as exc:
            is_rate_limit = getattr(exc, "code", None) == 429 or "429" in str(exc)
            if not is_rate_limit or attempt == max_retries:
                raise
            print(f"[429] Límite de cuota alcanzado. Reintento {attempt}/{max_retries} en {delay:.1f}s...")
            time.sleep(delay)
            delay = min(delay * 2, 60.0)

    raise RuntimeError("No fue posible generar embeddings tras agotar reintentos.")


def embed_query(query: str) -> list[float]:
    return embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
