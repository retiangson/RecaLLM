from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from faster_whisper import WhisperModel

from app.core.config import get_settings
from app.models.schemas import WhisperSegment, WhisperTranscription

logger = logging.getLogger(__name__)
settings = get_settings()


class WhisperService:
    """Manages multiple local Whisper models (tiny/small/medium)."""

    def __init__(self) -> None:
        self.models: Dict[str, WhisperModel] = {}
        self.root: Path = settings.whisper_models_root

    def _resolve_model_path(self, name: str) -> str | Path:
        # Allow both: folder under models/whisper, OR built-in model names in cache.
        path = self.root / name
        if path.exists():
            return path
        # If not found locally, fall back to name; faster-whisper will use its cache.
        return name

    def _get_model(self, name: Optional[str]) -> WhisperModel:
        if not name:
            name = settings.whisper_default_model
        name = name.strip()
        if name not in self.models:
            model_path = self._resolve_model_path(name)
            device = "cpu"
            if settings.device == "auto":
                import torch

                if torch.cuda.is_available():
                    device = "cuda"
                elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    device = "mps"
            elif settings.device in {"cuda", "mps"}:
                device = settings.device

            logger.info(
                "Loading Whisper model '%s' from %s on device %s",
                name,
                model_path,
                device,
            )
            self.models[name] = WhisperModel(
                str(model_path),
                device=device,
                compute_type=settings.whisper_compute_type,
            )
        return self.models[name]

    def transcribe_file(
        self,
        file_path: str,
        model_name: Optional[str] = None,
        language: Optional[str] = None,
        task: str = "transcribe",
    ) -> WhisperTranscription:
        model = self._get_model(model_name)

        segments, info = model.transcribe(
            file_path,
            task=task,
            language=language,
        )

        seg_models: List[WhisperSegment] = []
        full_text_parts: List[str] = []

        for seg in segments:
            seg_text = seg.text.strip()
            if not seg_text:
                continue
            seg_models.append(
                WhisperSegment(start=float(seg.start), end=float(seg.end), text=seg_text)
            )
            full_text_parts.append(seg_text)

        full_text = " ".join(full_text_parts).strip()

        return WhisperTranscription(
            model=model_name or settings.whisper_default_model,
            language=info.language,
            task=task,
            text=full_text,
            segments=seg_models,
        )
