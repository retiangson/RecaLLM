from __future__ import annotations

import tempfile
from typing import Optional

from fastapi import APIRouter, Depends, UploadFile, File, Query

from app.models.schemas import BaseResponse
from app.services.whisper_service import WhisperService

router = APIRouter(prefix="", tags=["speech"])


def get_whisper_service() -> WhisperService:
    return WhisperService()


@router.post("/transcribe", response_model=BaseResponse)
async def transcribe(
    file: UploadFile = File(...),
    model: Optional[str] = Query(
        None,
        description="Whisper model name: tiny, tiny.en, small, small.en, medium, medium.en",
    ),
    language: Optional[str] = Query(
        None,
        description="Optional language code (e.g. 'en'); if omitted, Whisper will auto-detect.",
    ),
    task: str = Query(
        "transcribe",
        pattern="^(transcribe|translate)$",
        description="Task type: transcribe (speech->same language) or translate (speech->English).",
    ),
    svc: WhisperService = Depends(get_whisper_service),
):
    """Transcribe an uploaded audio file using local Whisper model."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=file.filename or ".audio")
    contents = await file.read()
    tmp.write(contents)
    tmp.flush()
    tmp.close()

    result = svc.transcribe_file(tmp.name, model_name=model, language=language, task=task)
    return BaseResponse(
        success=True,
        data=result.dict(),
        error=None,
    )
