import json
from pathlib import Path
from src.generator import generate_answer
from src.retriever import retrieve

# Desplazamiento entre la página física del PDF y la página impresa "1" del manual.
# Verifica en tu visor qué número de página PDF corresponde a la página "1" (Part I. Tutorial).
PDF_PAGE_OFFSET = 42
PAGE_TOLERANCE = 2


def evaluate(questions_file: str = "eval/questions.json", output_file: str = "eval/results.json") -> None:
    questions = json.loads(Path(questions_file).read_text(encoding="utf-8"))
    results = []
    hits = 0
    in_domain_total = 0

    for q in questions:
        chunks = retrieve(q["question"])
        answer = generate_answer(q["question"], chunks)
        retrieved_pdf_pages = [c.page_number for c in chunks]
        retrieved_doc_pages = [p - PDF_PAGE_OFFSET for p in retrieved_pdf_pages]

        expected_pages = q["reference_doc_pages"]
        if expected_pages:
            in_domain_total += 1
            hit = any(
                abs(rp - ep) <= PAGE_TOLERANCE
                for rp in retrieved_doc_pages
                for ep in expected_pages
            )
            hits += int(hit)
        else:
            # Para preguntas fuera del manual, éxito = abstención explícita
            hit = "no contiene información suficiente" in answer.lower()

        record = {
            **q,
            "retrieved_pdf_pages": retrieved_pdf_pages,
            "retrieved_estimated_doc_pages": retrieved_doc_pages,
            "retrieved_sections": [c.section_title for c in chunks],
            "top_similarity": round(chunks[0].similarity, 3) if chunks else 0.0,
            "retrieval_or_abstention_ok": hit,
            "observed_result": answer,
        }
        results.append(record)
        print(
            f"[{q['id']}] OK={hit} | Págs estimadas={retrieved_doc_pages} "
            f"| Top sim={record['top_similarity']}"
        )

    Path(output_file).write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nHit Rate@k (preguntas en dominio): {hits}/{in_domain_total}")
    print(f"Resultados completos guardados en {output_file}")


if __name__ == "__main__":
    evaluate()
