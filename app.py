"""FastAPI server for Mini MeowGPT v4 × Qwen3-Embedding-0.6B Cross-Modal Feline Audio Studio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.audio_utils import TARGET_SR, load_audio_mono, normalize_audio, trim_silence
from src.inference import MeowEngine

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

app = FastAPI(title="Mini MeowGPT v4 × Qwen3 · 赛博猫语原意互译实验室", version="2.0.0")
engine: Optional[MeowEngine] = None


def get_engine() -> MeowEngine:
    global engine
    if engine is None:
        ckpt = os.environ.get("MEOWGPT_CKPT", "meowgpt_v4_semantic.pt")
        engine = MeowEngine(ROOT, meowgpt_ckpt_name=ckpt)
    return engine


class GenerateRequest(BaseModel):
    mood_key: str = "food"
    intent_key: Optional[str] = None
    temperature: float = 0.86
    top_p: float = 0.90
    cfg_scale: float = 2.3
    max_seconds: float = 2.8
    phrase_style: str = "multi"
    seed: Optional[int] = None


class TextToMeowRequest(BaseModel):
    text: str
    temperature: float = 0.86
    cfg_scale: float = 2.4
    max_seconds: float = 3.0
    split_clauses: bool = True
    back_translate: bool = True
    back_lang: str = "zh"
    session_id: str = "default"
    reset_memory: bool = False
    seed: Optional[int] = None


@app.on_event("startup")
def startup_load():
    get_engine()


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>MeowGPT Web UI not built yet.</h1>")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/info")
def api_info():
    return get_engine().get_info()


@app.post("/api/reset-memory")
def api_reset_memory(session_id: str = "default"):
    get_engine().reset_memory(session_id)
    return {"ok": True, "session_id": session_id}


@app.get("/api/demo/{filename}")
def api_demo_file(filename: str):
    eng = get_engine()
    safe_name = Path(filename).name
    target = eng.demo_dir / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Demo audio not found")
    return FileResponse(target, media_type="audio/wav")


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    return get_engine().generate_meow(
        mood_key=req.mood_key,
        intent_key=req.intent_key,
        temperature=req.temperature,
        top_p=req.top_p,
        cfg_scale=req.cfg_scale,
        max_seconds=req.max_seconds,
        phrase_style=req.phrase_style,
        seed=req.seed,
    )


@app.post("/api/text-to-meow")
def api_text_to_meow(req: TextToMeowRequest):
    try:
        return get_engine().translate_text_to_meow(
            text=req.text,
            temperature=req.temperature,
            cfg_scale=req.cfg_scale,
            max_seconds=req.max_seconds,
            split_clauses=req.split_clauses,
            back_translate=req.back_translate,
            back_lang=req.back_lang,
            session_id=req.session_id,
            reset_memory=req.reset_memory,
            seed=req.seed,
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))


async def _resolve_audio_input(eng: MeowEngine, file: Optional[UploadFile], demo_filename: Optional[str]):
    if file is not None:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="上传的音频文件为空")
        try:
            wav = eng.decode_uploaded_audio(raw, file.filename or "record.wav")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    elif demo_filename:
        safe_name = Path(demo_filename).name
        target = eng.demo_dir / safe_name
        if not target.exists():
            raise HTTPException(status_code=404, detail="未找到内置真猫样本")
        wav, _ = load_audio_mono(target, TARGET_SR)
        wav = normalize_audio(trim_silence(wav, TARGET_SR))
    else:
        raise HTTPException(status_code=400, detail="请先录音、上传猫叫音频，或选择一个内置真猫样本")

    if len(wav) < int(TARGET_SR * 0.12):
        raise HTTPException(status_code=400, detail="音频太短啦，请至少录满 0.3 秒猫叫～")
    return wav


@app.post("/api/meow-to-text")
async def api_meow_to_text(
    file: Optional[UploadFile] = File(default=None),
    demo_filename: Optional[str] = Form(default=None),
    lang: str = Form(default="zh"),
):
    eng = get_engine()
    wav = await _resolve_audio_input(eng, file, demo_filename)
    return eng.translate_meow_to_text(wav=wav, lang=lang)


@app.post("/api/converse")
async def api_converse(
    file: Optional[UploadFile] = File(default=None),
    demo_filename: Optional[str] = Form(default=None),
    reply_mood: str = Form(default="auto"),
    temperature: float = Form(default=0.88),
    cfg_scale: float = Form(default=2.3),
    max_seconds: float = Form(default=2.0),
    session_id: str = Form(default="default"),
    seed: Optional[int] = Form(default=None),
):
    eng = get_engine()
    wav = await _resolve_audio_input(eng, file, demo_filename)
    return eng.converse_with_cat(
        wav=wav,
        reply_mood=reply_mood,
        temperature=temperature,
        cfg_scale=cfg_scale,
        max_seconds=max_seconds,
        session_id=session_id,
        seed=seed,
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
