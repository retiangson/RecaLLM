from __future__ import annotations

import logging

import soundfile as sf
import numpy as np
import stt  # provided by coqui-stt

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class CoquiTranscriber:
    def __init__(self) -> None:
        logger.info("Loading Coqui-STT model from %s", settings.stt_model_path)
        self.model = stt.Model(str(settings.stt_model_path))

    def transcribe(self, file_path: str) -> str:
        """Transcribe entire audio file to text using Coqui-STT.

        Uses soundfile to decode and converts to 16k mono if needed.
        """
        audio, samplerate = sf.read(file_path, always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        target_rate = 16000
        if samplerate != target_rate:
            duration = audio.shape[0] / samplerate
            new_len = int(duration * target_rate)
            audio = np.interp(
                np.linspace(0.0, 1.0, new_len, endpoint=False),
                np.linspace(0.0, 1.0, audio.shape[0], endpoint=False),
                audio,
            )
            samplerate = target_rate

        if audio.dtype != np.float32:
            audio = audio.astype("float32")

        # Coqui expects 16-bit PCM
        audio_int16 = (audio * 32767).astype("int16")
        text = self.model.stt(audio_int16)
        return text.strip()
