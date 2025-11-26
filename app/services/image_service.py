from __future__ import annotations

import logging

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class ImageService:
    def __init__(self) -> None:
        self.pipe: StableDiffusionPipeline | None = None

    def _ensure_loaded(self) -> None:
        if self.pipe is not None:
            return
        logger.info("Lazy-loading Stable Diffusion from %s", settings.sd_model_path)
        self.pipe = StableDiffusionPipeline.from_pretrained(settings.sd_model_path)
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        )
        self.pipe.to(device)
        logger.info("Stable Diffusion loaded on device %s", device)

    def generate_image(
        self, prompt: str, width: int, height: int, steps: int
    ) -> Image.Image:
        self._ensure_loaded()
        assert self.pipe is not None
        img = self.pipe(
            prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
        ).images[0]
        return img
