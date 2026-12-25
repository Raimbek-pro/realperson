from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import settings
from app.organism import Organism

organism = Organism(settings)
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await organism.ensure_seeded()
    organism.start_background_loop()
    yield
    await organism.stop_background_loop()


app = FastAPI(title="RealPerson — Local Organism Prototype", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str


class TickRequest(BaseModel):
    elapsed_minutes: float = 15.0
    force_action: str | None = None


class FeedbackRequest(BaseModel):
    turn_id: int
    rating: str  # "good" | "robotic"
    ideal_reply: str = ""


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def get_state():
    return await organism.get_state()


@app.post("/api/chat")
async def chat(req: ChatRequest):
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    return await organism.handle_user_message(text)


@app.post("/api/tick")
async def manual_tick(req: TickRequest):
    try:
        return await organism.run_thought_tick(
            simulated_elapsed_seconds=req.elapsed_minutes * 60.0, force_action=req.force_action
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/threads")
async def threads():
    return {"active": organism.threads.active(), "recent": organism.threads.recent(limit=20)}


@app.post("/api/sleep")
async def sleep_cycle():
    return await organism.run_sleep_cycle()


@app.post("/api/feedback")
async def feedback(req: FeedbackRequest):
    if req.rating not in ("good", "robotic"):
        raise HTTPException(status_code=400, detail="rating must be 'good' or 'robotic'")
    ok = organism.dataset_store.rate_turn(req.turn_id, req.rating, req.ideal_reply)
    if not ok:
        raise HTTPException(status_code=404, detail="Turn not found")
    return {"ok": True, "dataset_stats": organism.dataset_store.stats()}


@app.post("/api/export")
async def export_dataset():
    return organism.dataset_store.export_jsonl(organism.data_dir / "training")
