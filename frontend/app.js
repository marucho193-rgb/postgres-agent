const questionEl = document.getElementById("question");
const topKEl = document.getElementById("topK");
const askBtn = document.getElementById("askBtn");
const answerEl = document.getElementById("answer");
const sourcesEl = document.getElementById("sourcesList");

function renderSources(sources) {
    sourcesEl.innerHTML = "";
    if (!Array.isArray(sources) || sources.length === 0) {
        sourcesEl.textContent = "Sin fuentes recuperadas.";
        return;
    }

    sources.forEach((src, idx) => {
        const item = document.createElement("div");
        item.className = "source-item";
        const codeTag = src.has_code ? " [CODE]" : "";
        const sim = Number(src.similarity).toFixed(3);
        item.textContent = `#${idx + 1} | PÁG. ${src.page_number} | ${src.section_title} | SIM ${sim}${codeTag}`;
        sourcesEl.appendChild(item);
    });
}

async function runQuery() {
    const question = questionEl.value.trim();
    if (!question) return;

    askBtn.disabled = true;
    answerEl.textContent = "Procesando consulta...";
    sourcesEl.textContent = "Buscando en pgvector...";

    const payload = { question };
    if (topKEl.value) {
        payload.top_k = parseInt(topKEl.value, 10);
    }

    try {
        const response = await fetch("/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await response.json();

        if (!response.ok) {
            answerEl.textContent = data.detail || "Error en la consulta.";
            sourcesEl.textContent = "—";
            return;
        }

        answerEl.textContent = data.answer;
        renderSources(data.sources);
    } catch {
        answerEl.textContent = "Error de conexión con Postgres agent.";
        sourcesEl.textContent = "—";
    } finally {
        askBtn.disabled = false;
    }
}

askBtn.addEventListener("click", runQuery);
questionEl.addEventListener("keydown", (event) => {
    if (event.ctrlKey && event.key === "Enter") {
        runQuery();
    }
});