from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import imageio.v3 as iio
from PIL import Image

from app.core.config import get_settings
from .image_service import ImageService

logger = logging.getLogger(__name__)
settings = get_settings()


class VideoService:
    def __init__(self, image_service: ImageService) -> None:
        self.image_service = image_service
        self.output_dir = settings.data_dir / "videos"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_video(
        self,
        prompt: str,
        num_frames: int,
        fps: int,
        width: int,
        height: int,
        steps: int,
    ) -> Path:
        frames: List[Image.Image] = []
        for i in range(num_frames):
            img = self.image_service.generate_image(
                f"{prompt}, frame {i+1} of {num_frames}",
                width=width,
                height=height,
                steps=steps,
            )
            frames.append(img)

        existing = list(self.output_dir.glob("video_*.mp4"))
        video_idx = len(existing) + 1
        video_path = self.output_dir / f"video_{video_idx:08d}.mp4"

        iio.imwrite(
            video_path,
            [iio.asarray(frame) for frame in frames],
            fps=fps,
        )
        return video_path
