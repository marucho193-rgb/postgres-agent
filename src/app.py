import argparse
import time
from pathlib import Path
from src.db import get_ingested_pages, insert_chunks
from src.embeddings import embed_texts
from src.generator import generate_answer
from src.ingest import extract_pdf_chunks
from src.retriever import retrieve


def run_ingest(
    pdf_path: str,
    start_page: int,
    end_page: int | None,
    batch_size: int,
    pause_seconds: float,
) -> None:
    doc_name = Path(pdf_path).name
    already_done = get_ingested_pages(doc_name)
    print(f"Páginas ya indexadas para {doc_name}: {len(already_done)}")

    chunks = extract_pdf_chunks(
        pdf_path,
        start_page=start_page,
        end_page=end_page,
        skip_pages=already_done,
    )
    print(f"Fragmentos nuevos a procesar: {len(chunks)}")

    total = len(chunks)
    for i in range(0, total, batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c.content for c in batch]
        vectors = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        rows = [
            {
                "document_name": c.document_name,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "chunk_index": c.chunk_index,
                "has_code": c.has_code,
                "content": c.content,
                "embedding": vec,
            }
            for c, vec in zip(batch, vectors)
        ]
        insert_chunks(rows)
        done = min(i + batch_size, total)
        print(f"Progreso: {done}/{total} fragmentos ({done * 100 / total:.1f}%)")
        if pause_seconds > 0:
            time.sleep(pause_seconds)

    print("Ingesta finalizada.")


def run_ask(question: str, top_k: int | None) -> None:
    chunks = retrieve(question, top_k=top_k)
    print(f"\nFragmentos recuperados: {len(chunks)}")
    for idx, c in enumerate(chunks, start=1):
        code_flag = " [CÓDIGO]" if c.has_code else ""
        print(
            f"  {idx}. pág. PDF {c.page_number} | {c.section_title} | "
            f"sim={c.similarity:.3f}{code_flag}"
        )

    answer = generate_answer(question, chunks)
    print("\n--- RESPUESTA ---")
    print(answer)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG sobre el manual de PostgreSQL 19.0")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Ingerir el PDF en PostgreSQL + pgvector")
    p_ing.add_argument("--pdf", default="data/postgresql-19-US.pdf")
    p_ing.add_argument("--start-page", type=int, default=1)
    p_ing.add_argument("--end-page", type=int, default=None)
    p_ing.add_argument("--batch-size", type=int, default=32)
    p_ing.add_argument("--pause", type=float, default=1.0, help="Pausa entre lotes (seg)")

    p_ask = sub.add_parser("ask", help="Hacer una pregunta al sistema RAG")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--top-k", type=int, default=None)

    args = parser.parse_args()
    if args.command == "ingest":
        run_ingest(args.pdf, args.start_page, args.end_page, args.batch_size, args.pause)
    elif args.command == "ask":
        run_ask(args.question, args.top_k)


if __name__ == "__main__":
    main()
