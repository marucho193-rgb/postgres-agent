from dataclasses import dataclass
from src.config import settings
from src.db import get_connection
from src.embeddings import embed_query


@dataclass
class RetrievedChunk:
    id: int
    document_name: str
    page_number: int
    section_title: str
    has_code: bool
    content: str
    distance: float

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance


def retrieve(
    question: str,
    top_k: int | None = None,
    max_distance: float | None = None,
) -> list[RetrievedChunk]:
    k = top_k or settings.top_k
    threshold = max_distance if max_distance is not None else settings.max_cosine_distance
    query_vec = embed_query(question)

    # Consulta directa a pgvector: <=> calcula la distancia coseno (0 = idéntico, 2 = opuesto)
    sql = """
        SELECT
            id,
            document_name,
            page_number,
            section_title,
            has_code,
            content,
            (embedding <=> %s::vector) AS distance
        FROM document_chunks
        WHERE (embedding <=> %s::vector) <= %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (query_vec, query_vec, threshold, query_vec, k))
            rows = cur.fetchall()

    return [
        RetrievedChunk(
            id=r[0],
            document_name=r[1],
            page_number=r[2],
            section_title=r[3] or "Sin sección",
            has_code=r[4],
            content=r[5],
            distance=float(r[6]),
        )
        for r in rows
    ]
