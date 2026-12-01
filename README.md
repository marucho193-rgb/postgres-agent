# Sistema RAG sobre el Manual de PostgreSQL 19.0

Implementación en Python puro (sin LangChain ni LlamaIndex) usando **PostgreSQL + pgvector** y **Gemini API** (`google-genai`).

## Requisitos previos
- Python 3.11+
- Docker y Docker Compose
- Clave de API gratuita de [Google AI Studio](https://aistudio.google.com/)
- Archivo `postgresql-19-US.pdf` ubicado en `data/postgresql-19-US.pdf`

## Inicio rápido

1. Crear entorno virtual e instalar dependencias:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # En Windows: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Configurar variables de entorno:
   ```bash
   cp .env.example .env
   # Edita .env con tu GEMINI_API_KEY
   ```

3. Levantar PostgreSQL con `pgvector`:
   ```bash
   docker compose up -d
   docker compose ps
   ```

4. Ingerir el manual (prueba rápida o ingesta completa reanudable):
   ```bash
   # Prueba rápida (páginas 180 a 220)
   python -m src.app ingest --start-page 180 --end-page 220 --batch-size 32 --pause 1.5

   # Ingesta completa (si alcanza cuota diaria, vuelve a ejecutar al día siguiente)
   python -m src.app ingest --batch-size 32 --pause 1.5
   ```

5. Consultar en lenguaje natural:
   ```bash
   python -m src.app ask "¿Cómo funciona un índice parcial en PostgreSQL y cuándo conviene usarlo?"
   ```

6. Ejecutar evaluación:
   ```bash
   python -m eval.evaluate
   ```
