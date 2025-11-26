from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import soundfile as sf
import numpy as np
from vosk import Model, KaldiRecognizer

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class VoskSegment:
    start: float
    end: float
    text: str


class VoskTranscriber:
    def __init__(self) -> None:
        logger.info("Loading Vosk model from %s", settings.vosk_model_path)
        self.model = Model(str(settings.vosk_model_path))

    def transcribe(self, file_path: str) -> tuple[str, List[VoskSegment]]:
        """Transcribe audio using Vosk, returning text and segments.

        Uses soundfile to decode arbitrary formats, converts to 16k mono PCM,
        and feeds chunks to KaldiRecognizer.
        """
        audio, samplerate = sf.read(file_path, always_2d=False)
        # Convert to mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        target_rate = 16000
        if samplerate != target_rate:
            # Simple resample using numpy (for high quality use resampy or torchaudio)
            duration = audio.shape[0] / samplerate
            new_len = int(duration * target_rate)
            audio = np.interp(
                np.linspace(0.0, 1.0, new_len, endpoint=False),
                np.linspace(0.0, 1.0, audio.shape[0], endpoint=False),
                audio,
            )
            samplerate = target_rate

        # Convert float32 [-1,1] to int16 PCM bytes
        if audio.dtype != np.float32:
            audio = audio.astype("float32")
        pcm16 = (audio * 32767).astype("int16").tobytes()

        rec = KaldiRecognizer(self.model, samplerate)
        rec.SetWords(True)

        step = 4000  # samples per chunk
        idx = 0
        segments: List[VoskSegment] = []
        text_parts: List[str] = []

        # iterate over PCM bytes in blocks
        while idx < len(pcm16):
            chunk = pcm16[idx : idx + step * 2]  # 2 bytes per sample
            idx += step * 2
            if rec.AcceptWaveform(chunk):
                res = rec.Result()
            else:
                res = rec.PartialResult()
            # Only parse full results for segments
            if '"result"' in res:
                try:
                    import json
                    jr = json.loads(res)
                    words = jr.get("result", [])
                    if words:
                        start = words[0].get("start", 0.0)
                        end = words[-1].get("end", 0.0)
                        seg_text = jr.get("text", "").strip()
                        if seg_text:
                            segments.append(
                                VoskSegment(start=start, end=end, text=seg_text)
                            )
                            text_parts.append(seg_text)
                except Exception:
                    continue

        # Final result
        final = rec.FinalResult()
        try:
            import json
            jr = json.loads(final)
            seg_text = jr.get("text", "").strip()
            if seg_text:
                text_parts.append(seg_text)
        except Exception:
            pass

        full_text = " ".join(text_parts).strip()
        return full_text, segments
