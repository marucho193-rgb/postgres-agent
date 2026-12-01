from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.generator import generate_answer
from src.retriever import retrieve

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
INDEX_HTML = FRONTEND_DIR / "index.html"

app = FastAPI(title="Postgres agent")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class QuestionRequest(BaseModel):
    question: str
    top_k: int | None = None


@app.get("/", response_class=FileResponse)
def home():
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="No se encontró frontend/index.html.")
    return FileResponse(INDEX_HTML)


@app.post("/ask")
def ask_endpoint(req: QuestionRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    try:
        chunks = retrieve(question, top_k=req.top_k)
        answer = generate_answer(question, chunks)
        sources = [
            {
                "page_number": int(c.page_number),
                "section_title": c.section_title,
                "similarity": round(float(c.similarity), 3),
                "has_code": bool(c.has_code),
            }
            for c in chunks
        ]
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
        }
    except Exception as e:
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            raise HTTPException(
                status_code=429,
                detail="Cuota diaria de Gemini agotada (429). Intenta nuevamente cuando se reinicie el límite.",
            )
        raise HTTPException(status_code=500, detail=msg)