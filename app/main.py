from __future__ import annotations

import json
import sys
from pathlib import Path

# Support running as `python app/main.py` by ensuring the project root is on sys.path
if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Request, Form, UploadFile, File, HTTPException, Body
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

from app.config import SIMILARITY_THRESHOLD, FAQ_PATH, FALLBACK_BN
from app.filters import filter_faqs
from app.rag_retriever import RAGRetriever
from app.utils_text import normalize_bn
from app.voice_mode import stt_listen_bn, tts_speak_bn

app = FastAPI(title="Bangla RAG Chatbot (FAQ)")

BASE_DIR = Path(__file__).resolve().parent.parent
FAQ_FILE = BASE_DIR / FAQ_PATH
FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="14%" x2="86%" y1="12%" y2="88%"><stop stop-color="#6B43FF" offset="0%"/><stop stop-color="#7D5CFF" offset="50%"/><stop stop-color="#9A7CFF" offset="100%"/></linearGradient></defs><rect width="64" height="64" rx="14" fill="url(#g)"/><path fill="#fff" d="M32 16c4 0 7 3.1 7 6.9v9.2c0 3.8-3 6.9-7 6.9s-7-3.1-7-6.9v-9.2C25 19.1 28 16 32 16zm0 28.8c4.9 0 9.8-2.5 9.8-8.1h3.5C45.3 44.6 39.4 48 32 48s-13.3-3.4-13.3-11.3h3.5c0 5.6 4.9 8.1 9.8 8.1z"/></svg>"""

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

retriever = RAGRetriever()

load_dotenv()

def load_faqs():
    with open(FAQ_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def run_rag(question_bn: str):
    faqs = load_faqs()
    question_bn = normalize_bn(question_bn)

    # 1) Let the model pick the best-matching FAQ to classify topic/difficulty
    classification = retriever.retrieve_best(faqs, question_bn)
    predicted_topic = classification.matched_topic_bn if classification.found else ""
    predicted_difficulty = classification.matched_difficulty_bn if classification.found else ""

    # 2) Metadata filtering with predicted class
    subset = filter_faqs(faqs, topic_bn=predicted_topic, difficulty_bn=predicted_difficulty)

    # 3) Retrieval second (within the filtered subset)
    result = retriever.retrieve_best(subset, question_bn) if subset else classification

    # 4) Fallback logic
    fallback = (not subset) or (not result.found) or (result.score < SIMILARITY_THRESHOLD)
    answer = FALLBACK_BN if fallback else result.answer_bn

    return {
        "question": question_bn,
        "answer": answer,
        "score": None if fallback else round(result.score, 3),
        "matched_question": "" if fallback else result.matched_question_bn,
        "matched_topic": predicted_topic if predicted_topic else "",
        "matched_difficulty": predicted_difficulty if predicted_difficulty else "",
        "fallback": fallback,
    }

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "question": "",
            "answer": "",
            "score": None,
            "matched_question": "",
            "matched_topic": "",
            "matched_difficulty": "",
            "fallback": False,
        },
    )

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(content=FAVICON_SVG, media_type="image/svg+xml")

@app.post("/api/ask")
async def api_ask(payload: dict = Body(...)):
    question_bn = payload.get("question_bn") or ""
    if not question_bn:
        raise HTTPException(status_code=400, detail="question_bn is required")
    data = run_rag(question_bn)
    return JSONResponse(data)

@app.post("/voice/tts")
async def voice_tts(text_bn: str = Form(...)):
    """Convert Bangla text to speech using Gemini TTS."""
    audio_path = tts_speak_bn(text_bn, filename="tts_output.mp3")
    if not audio_path:
        raise HTTPException(status_code=500, detail="TTS failed or not configured.")
    return FileResponse(
        audio_path,
        media_type="audio/mpeg",
        filename=Path(audio_path).name,
    )

@app.post("/voice/stt")
async def voice_stt(file: UploadFile = File(...)):
    """Speech-to-text using Whisper (OpenAI)."""
    audio_bytes = await file.read()
    text = stt_listen_bn(audio_bytes, file.filename)
    if text is None:
        raise HTTPException(status_code=500, detail="STT failed or not configured.")
    return {"text_bn": text}

@app.post("/ask", response_class=HTMLResponse)
def ask(
    request: Request,
    question_bn: str = Form(...),
):
    data = run_rag(question_bn)
    return templates.TemplateResponse("index.html", {"request": request, **data})
