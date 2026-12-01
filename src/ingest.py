import re
from dataclasses import dataclass
from pathlib import Path
import fitz  # PyMuPDF


@dataclass
class Chunk:
    document_name: str
    page_number: int
    section_title: str
    chunk_index: int
    has_code: bool
    content: str


# Patrones típicos de encabezados, pies y títulos del manual de PostgreSQL
HEADER_RE = re.compile(r"^PostgreSQL\s+19\.0\s+Documentation$", re.IGNORECASE)
PAGE_NUM_RE = re.compile(r"^(?:[ivxlcdm]+|\d+)$", re.IGNORECASE)
SECTION_RE = re.compile(
    r"^(?:Chapter\s+\d+\..+|\d+\.\d+(?:\.\d+)?\.\s+.+|Appendix\s+[A-Z]\..+)$"
)
MONO_HINTS = ("mono", "courier", "consolas", "fixed", "typewriter")


def _is_monospace(font_name: str) -> bool:
    low = font_name.lower()
    return any(hint in low for hint in MONO_HINTS)


def _extract_page_blocks(page: fitz.Page) -> tuple[list[tuple[str, bool]], str | None]:
    """
    Extrae bloques (texto, es_codigo) de una página descartando
    encabezados (franja superior) y pies de página (franja inferior).
    """
    page_height = page.rect.height
    top_margin = page_height * 0.06
    bottom_margin = page_height * 0.93

    blocks_out: list[tuple[str, bool]] = []
    detected_section: str | None = None

    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # Solo bloques de texto
            continue

        y0, y1 = block["bbox"][1], block["bbox"][3]
        if y1 < top_margin or y0 > bottom_margin:
            continue

        lines_text: list[str] = []
        mono_chars = 0
        total_chars = 0

        for line in block.get("lines", []):
            line_str = ""
            for span in line.get("spans", []):
                text = span.get("text", "")
                if not text:
                    continue
                line_str += text
                n_chars = len(text.strip())
                total_chars += n_chars
                if _is_monospace(span.get("font", "")):
                    mono_chars += n_chars

            cleaned_line = line_str.rstrip()
            if cleaned_line:
                lines_text.append(cleaned_line)

        if not lines_text or total_chars == 0:
            continue

        raw_block = "\n".join(lines_text).strip()
        if HEADER_RE.match(raw_block) or PAGE_NUM_RE.match(raw_block):
            continue

        # Detecta títulos de capítulo/sección para mantener el metadato actualizado
        first_line = lines_text[0].strip()
        if SECTION_RE.match(first_line):
            detected_section = first_line[:160]

        is_code = (mono_chars / total_chars) >= 0.70

        if is_code:
            # Preserva saltos de línea e indentación en código
            blocks_out.append((f"```\n{raw_block}\n```", True))
        else:
            # Une palabras cortadas por guion al final de línea solo en prosa
            prose = re.sub(r"(\w)-\n(\w)", r"\1\2", raw_block)
            prose = re.sub(r"\s*\n\s*", " ", prose)
            prose = re.sub(r"[ \t]{2,}", " ", prose).strip()
            blocks_out.append((prose, False))

    return blocks_out, detected_section


def _chunk_blocks(
    blocks: list[tuple[str, bool]],
    max_chars: int = 1800,
    overlap_chars: int = 250,
) -> list[tuple[str, bool]]:
    """
    Agrupa bloques respetando unidades completas (párrafos y bloques de código).
    Nunca corta un bloque ```...``` salvo que supere 1.5x max_chars.
    """
    chunks: list[tuple[str, bool]] = []
    current_parts: list[str] = []
    current_len = 0
    current_has_code = False

    def flush():
        nonlocal current_parts, current_len, current_has_code
        if current_parts:
            chunks.append(("\n\n".join(current_parts), current_has_code))
            # Solapamiento: conserva la cola del último bloque si no es excesivamente larga
            tail = current_parts[-1]
            if len(tail) > overlap_chars and not tail.startswith("```"):
                tail = tail[-overlap_chars:]
            elif len(tail) > overlap_chars * 2:
                tail = ""
            current_parts = [tail] if tail else []
            current_len = len(tail)
            current_has_code = tail.startswith("```")

    for text, is_code in blocks:
        block_len = len(text)

        # Si el bloque cabe en el fragmento actual, se agrega completo
        if current_len + block_len + 2 <= max_chars:
            current_parts.append(text)
            current_len += block_len + 2
            current_has_code = current_has_code or is_code
            continue

        # Si el bloque es código y es manejable, cerramos el actual y lo dejamos íntegro
        if is_code and block_len <= int(max_chars * 1.5):
            flush()
            current_parts.append(text)
            current_len += block_len + 2
            current_has_code = True
            continue

        # Bloque muy largo: se cierra lo acumulado y se divide por líneas o frases
        flush()
        if block_len <= max_chars:
            current_parts.append(text)
            current_len += block_len + 2
            current_has_code = current_has_code or is_code
        else:
            step = max_chars - overlap_chars
            for i in range(0, block_len, step):
                piece = text[i : i + max_chars].strip()
                if piece:
                    chunks.append((piece, is_code))

    if current_parts:
        chunks.append(("\n\n".join(current_parts), current_has_code))

    return chunks


def extract_pdf_chunks(
    pdf_path: str | Path,
    start_page: int = 1,
    end_page: int | None = None,
    skip_pages: set[int] | None = None,
) -> list[Chunk]:
    """
    Recorre el PDF por rango de páginas (base 1) y retorna los fragmentos listos
    para generar embeddings.
    """
    path = Path(pdf_path)
    doc = fitz.open(path)
    total_pages = len(doc)
    last_page = min(end_page or total_pages, total_pages)
    skip = skip_pages or set()

    all_chunks: list[Chunk] = []
    current_section = "Front Matter / General"

    for page_num in range(start_page, last_page + 1):
        if page_num in skip:
            continue

        page = doc[page_num - 1]
        blocks, detected_section = _extract_page_blocks(page)
        if detected_section:
            current_section = detected_section

        if not blocks:
            continue

        page_chunks = _chunk_blocks(blocks)
        for idx, (text, has_code) in enumerate(page_chunks):
            # Prefijo ligero con contexto de sección para mejorar la recuperación
            enriched = f"[Section: {current_section}]\n{text}"
            all_chunks.append(
                Chunk(
                    document_name=path.name,
                    page_number=page_num,
                    section_title=current_section,
                    chunk_index=idx,
                    has_code=has_code,
                    content=enriched,
                )
            )

    doc.close()
    return all_chunks
