"""HTTP endpoints for the page and model readiness status."""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from .config import ASR_MODEL_ID

ROOT = Path(__file__).resolve().parent
router = APIRouter()


@router.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@router.get("/api/status")
def model_status(request: Request):
    model = request.app.state.transcriber
    return {
        "status": request.app.state.model_status,
        "message": request.app.state.model_error,
        "model": ASR_MODEL_ID,
        "device": model.device_name if model else None,
        "vram_total_gb": model.vram_total_gb if model else None,
    }
