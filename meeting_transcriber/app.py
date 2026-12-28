"""Small localhost web app for live meeting transcription without audio recording."""

import asyncio
import logging
import contextlib
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .http_routes import router as http_router
from .live import router as live_router
from .transcription import create_transcriber

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

ROOT = Path(__file__).resolve().parent

# Uvicorn's default level can leave application INFO logs hidden. Keep the
# pipeline diagnostics visible in the same terminal as the server.
app_logger = logging.getLogger("meeting_transcriber")
app_logger.setLevel(logging.INFO)
if not app_logger.handlers:
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    app_logger.addHandler(console)
app_logger.propagate = False


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.model_status = "loading"
    application.state.transcriber = None
    application.state.model_error = None

    async def load_model():
        try:
            application.state.transcriber = await asyncio.to_thread(create_transcriber)
            application.state.model_status = "ready"
        except Exception as exc:
            application.state.model_status = "error"
            application.state.model_error = str(exc)

    loading = asyncio.create_task(load_model())
    yield
    loading.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await loading
    model = application.state.transcriber
    if model:
        await model.close()


app = FastAPI(title="Meeting Transcriber", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.include_router(http_router)
app.include_router(live_router)
