from contextlib import contextmanager
from typing import Iterator
import psycopg
from pgvector.psycopg import register_vector
from src.config import settings


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(settings.dsn)
    register_vector(conn)
    try:
        yield conn
    finally:
        conn.close()


def get_ingested_pages(document_name: str) -> set[int]:
    """Devuelve las páginas ya almacenadas para permitir reanudar ingestas."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT page_number FROM document_chunks WHERE document_name = %s",
                (document_name,),
            )
            return {row[0] for row in cur.fetchall()}


def insert_chunks(rows: list[dict]) -> int:
    """Inserta un lote de fragmentos con sus embeddings ignorando duplicados."""
    sql = """
        INSERT INTO document_chunks (
            document_name, page_number, section_title,
            chunk_index, has_code, content, embedding
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (document_name, page_number, chunk_index) DO NOTHING
    """
    values = [
        (
            r["document_name"],
            r["page_number"],
            r["section_title"],
            r["chunk_index"],
            r["has_code"],
            r["content"],
            r["embedding"],
        )
        for r in rows
    ]
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, values)
        conn.commit()
    return len(values)
