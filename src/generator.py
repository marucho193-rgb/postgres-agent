import time
from google import genai
from google.genai import types
from google.genai.errors import APIError
from src.config import settings
from src.retriever import RetrievedChunk

_client = genai.Client(api_key=settings.gemini_api_key)

SYSTEM_INSTRUCTION = """Eres un asistente técnico especializado exclusivamente en el manual oficial de PostgreSQL 19.0.
Reglas obligatorias:
1. Responde ÚNICAMENTE con base en los fragmentos de contexto proporcionados. No utilices conocimiento previo externo.
2. Cita SIEMPRE la fuente de cada afirmación usando el formato [pág. X, Sección Y].
3. Si incluyes código SQL, comandos o sintaxis, reprodúcelos fielmente tal como aparecen en el contexto, sin inventar opciones ni parámetros.
4. Si el contexto proporcionado NO contiene información suficiente para responder la pregunta, responde explícitamente:
   "El contexto recuperado del manual no contiene información suficiente para responder esta pregunta."
5. Responde en español, manteniendo los comandos, palabras clave de SQL y nombres de parámetros en su forma original en inglés."""


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context_blocks = []
    for idx, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- FRAGMENTO {idx} | Documento: {c.document_name} | "
            f"Página PDF: {c.page_number} | Sección: {c.section_title} | "
            f"Similitud: {c.similarity:.3f} ---\n{c.content}"
        )
    context_text = "\n\n".join(context_blocks)
    return (
        f"CONTEXTO RECUPERADO:\n{context_text}\n\n"
        f"PREGUNTA DEL USUARIO:\n{question}\n\n"
        f"RESPUESTA (con citas obligatorias):"
    )


def generate_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return (
            "El contexto recuperado del manual no contiene información suficiente "
            "para responder esta pregunta (ningún fragmento superó el umbral de similitud)."
        )

    prompt = build_prompt(question, chunks)
    delay = 2.0
    for attempt in range(1, 5):
        try:
            response = _client.models.generate_content(
                model=settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.1,
                ),
            )
            return response.text or ""
        except APIError as exc:
            is_rate_limit = getattr(exc, "code", None) == 429 or "429" in str(exc)
            if not is_rate_limit or attempt == 4:
                raise
            time.sleep(delay)
            delay *= 2

    raise RuntimeError("Error generando la respuesta tras reintentos.")
