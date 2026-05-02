import os
import tempfile
from contextlib import asynccontextmanager

import librosa
from fastapi import FastAPI, File, HTTPException, UploadFile
from transformers import pipeline

AUDIO_MODEL = "MelodyMachine/Deepfake-audio-detection-V2"
ALLOWED_EXTENSIONS = {"mp3", "wav", "ogg", "m4a", "aac"}

audio_classifier = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global audio_classifier
    print(f"Carregando modelo {AUDIO_MODEL}...")
    audio_classifier = pipeline("audio-classification", model=AUDIO_MODEL, device=-1)
    print("Modelo carregado.")
    yield


app = FastAPI(lifespan=lifespan)


def is_ai_label(label: str) -> bool:
    label = label.lower()
    return any(k in label for k in ("fake", "spoof", "generated", "synthetic", "ai", "tts"))


def classify(audio_bytes: bytes, filename: str) -> dict:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"

    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        audio_array, _ = librosa.load(tmp_path, sr=16000, mono=True)
    finally:
        os.unlink(tmp_path)

    result = audio_classifier({"array": audio_array, "sampling_rate": 16000})[0]
    label = result["label"]
    score = result["score"]

    ai_score = round(score if is_ai_label(label) else 1.0 - score, 3)

    classification = (
        "ai" if ai_score >= 0.7
        else "inconclusive" if ai_score >= 0.4
        else "human"
    )

    if ai_score >= 0.7:
        explanation = [
            "Alta probabilidade de voz gerada por síntese de IA (TTS)",
            "Padrões acústicos inconsistentes com voz humana natural",
        ]
    elif ai_score >= 0.4:
        explanation = [
            "Padrões mistos — áudio pode ter sido processado ou sintetizado parcialmente",
            "Características acústicas ambíguas detectadas",
        ]
    else:
        explanation = [
            "Padrões acústicos consistentes com voz humana natural",
            "Nenhuma marca identificável de síntese por IA",
        ]

    explanation.append(f"Modelo utilizado: {AUDIO_MODEL}")

    return {
        "classification": classification,
        "ai_score": ai_score,
        "explanation": explanation,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    filename = file.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Formato não suportado. Envie: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()

    try:
        result = classify(content, filename)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Erro ao processar áudio: {str(e)}")

    result["filename"] = filename
    return result
