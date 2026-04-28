"""FastAPI wrapper around F5-TTS Python API.

Loads model once at startup; serializes inference under a lock (single GPU,
tight VRAM). Exposes /tts (wav out), /health, and /.
"""
import asyncio
import io
import os
import tempfile
import time
from pathlib import Path

import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from f5_tts.api import F5TTS

DEFAULT_REF_AUDIO = os.environ.get("F5TTS_DEFAULT_REF_AUDIO", "/refs/captivating-female-ref.wav")
DEFAULT_REF_TEXT_FILE = os.environ.get("F5TTS_DEFAULT_REF_TEXT_FILE", "/refs/captivating-female-ref.txt")
MODEL_NAME = os.environ.get("F5TTS_MODEL", "F5TTS_v1_Base")
DEVICE = os.environ.get("F5TTS_DEVICE", "cuda")

app = FastAPI(title="F5-TTS server", version="0.1")

_lock = asyncio.Lock()
_model: F5TTS | None = None
_default_ref_text: str = ""


def _load_model() -> F5TTS:
    global _default_ref_text
    if Path(DEFAULT_REF_TEXT_FILE).exists():
        _default_ref_text = Path(DEFAULT_REF_TEXT_FILE).read_text().strip()
    return F5TTS(model=MODEL_NAME, device=DEVICE)


@app.on_event("startup")
async def startup() -> None:
    global _model
    t0 = time.time()
    _model = _load_model()
    print(f"[startup] model loaded in {time.time() - t0:.1f}s on {DEVICE}", flush=True)


class TTSReq(BaseModel):
    text: str
    ref_audio: str | None = None
    ref_text: str | None = None
    speed: float = 1.0
    nfe_step: int = 16
    cfg_strength: float = 2.0
    cross_fade_duration: float = 0.15
    seed: int | None = None
    remove_silence: bool = False


@app.get("/")
def root() -> dict:
    return {
        "service": "f5-tts",
        "model": MODEL_NAME,
        "device": DEVICE,
        "default_ref_audio": DEFAULT_REF_AUDIO,
        "loaded": _model is not None,
    }


@app.get("/health")
def health() -> dict:
    free_mb = used_mb = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        free_mb = free // (1024 * 1024)
        used_mb = (total - free) // (1024 * 1024)
    return {"status": "ok" if _model is not None else "loading", "gpu_free_mb": free_mb, "gpu_used_mb": used_mb}


@app.post("/tts")
async def tts(req: TTSReq) -> Response:
    if _model is None:
        raise HTTPException(503, "model still loading")

    ref_audio = req.ref_audio or DEFAULT_REF_AUDIO
    ref_text = req.ref_text if req.ref_text is not None else _default_ref_text
    if not Path(ref_audio).exists():
        raise HTTPException(400, f"ref_audio not found: {ref_audio}")
    if not ref_text:
        raise HTTPException(400, "ref_text empty and no default file")

    async with _lock:
        t0 = time.time()
        try:
            wav, sr, _ = await asyncio.to_thread(
                _model.infer,
                ref_file=ref_audio,
                ref_text=ref_text,
                gen_text=req.text,
                nfe_step=req.nfe_step,
                cfg_strength=req.cfg_strength,
                cross_fade_duration=req.cross_fade_duration,
                speed=req.speed,
                seed=req.seed,
                remove_silence=req.remove_silence,
            )
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            return JSONResponse({"error": "CUDA OOM", "detail": str(e)}, status_code=503)
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": type(e).__name__, "detail": str(e)}, status_code=500)
        elapsed = time.time() - t0

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    audio_bytes = buf.getvalue()

    audio_seconds = len(wav) / sr if sr else 0.0
    return Response(
        content=audio_bytes,
        media_type="audio/wav",
        headers={
            "X-Elapsed-Seconds": f"{elapsed:.2f}",
            "X-Audio-Seconds": f"{audio_seconds:.2f}",
            "X-Realtime-Ratio": f"{(audio_seconds / elapsed):.2f}" if elapsed else "0",
            "X-Sample-Rate": str(sr),
        },
    )
