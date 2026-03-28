from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from loguru import logger
from pydantic import BaseModel
from pydantic_settings import BaseSettings

from app.model import load_model, predict as run_predict


class Settings(BaseSettings):
    MODEL_PATH: str = "models/brain_tumor_classifier.keras"
    MODEL_VERSION: str = "v1"


settings = Settings()

logger.info(f"Loading model from {settings.MODEL_PATH}")
model = load_model(settings.MODEL_PATH)
logger.info("Model ready")

app = FastAPI(title="Brain Tumor Classifier")


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    scores: dict[str, float]
    version: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> Any:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    image_bytes = await file.read()
    result = run_predict(model, image_bytes)
    return PredictionResponse(
        prediction=result["class"],
        confidence=result["confidence"],
        scores=result["scores"],
        version=settings.MODEL_VERSION,
    )
