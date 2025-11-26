from __future__ import annotations

import logging
import os
import tempfile
from typing import List

from app.models.schemas import TranscriptionResult, TranscriptionSegment
from .vosk_transcriber import VoskTranscriber
from .coqui_transcriber import CoquiTranscriber

logger = logging.getLogger(__name__)


class TranscriptionService:
    def __init__(self) -> None:
        self.vosk = None
        self.coqui = None

    def _ensure_vosk(self) -> VoskTranscriber:
        if self.vosk is None:
            self.vosk = VoskTranscriber()
        return self.vosk

    def _ensure_coqui(self) -> CoquiTranscriber:
        if self.coqui is None:
            self.coqui = CoquiTranscriber()
        return self.coqui

    def _save_temp(self, file) -> str:
        # file is a SpooledTemporaryFile-like object, e.g. UploadFile.file
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        contents = file.read()
        tmp.write(contents)
        tmp.flush()
        tmp.close()
        return tmp.name

    def transcribe_file(self, upload_file, mode: str) -> List[TranscriptionResult]:
        """Transcribe an uploaded file using chosen mode.

        mode:
          - 'fast' => Vosk only
          - 'accurate' => Coqui only
          - 'hybrid' => both
        """
        mode = (mode or "hybrid").lower()
        tmp_path = self._save_temp(upload_file.file)
        results: List[TranscriptionResult] = []

        try:
            if mode in ("fast", "hybrid"):
                try:
                    v = self._ensure_vosk()
                    text, segments = v.transcribe(tmp_path)
                    seg_models = [
                        TranscriptionSegment(start=s.start, end=s.end, text=s.text)
                        for s in segments
                    ] or None
                    results.append(
                        TranscriptionResult(
                            engine="vosk",
                            text=text,
                            segments=seg_models,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.error("Vosk transcription failed: %s", exc)

            if mode in ("accurate", "hybrid"):
                try:
                    c = self._ensure_coqui()
                    text = c.transcribe(tmp_path)
                    results.append(
                        TranscriptionResult(engine="coqui-stt", text=text, segments=None)
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.error("Coqui transcription failed: %s", exc)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        return results
