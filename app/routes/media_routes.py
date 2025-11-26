from __future__ import annotations

import io
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse, FileResponse

from app.models.schemas import ImageRequest, VideoRequest
from app.services.image_service import ImageService
from app.services.video_service import VideoService

router = APIRouter(prefix="", tags=["media"])


def get_image_service() -> ImageService:
    return ImageService()


def get_video_service(
    image_service: ImageService = Depends(get_image_service),
) -> VideoService:
    return VideoService(image_service=image_service)


@router.post("/image")
async def image_endpoint(
    req: ImageRequest,
    image_service: ImageService = Depends(get_image_service),
):
    img = image_service.generate_image(
        prompt=req.prompt,
        width=req.width,
        height=req.height,
        steps=req.num_inference_steps,
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


@router.post("/video")
async def video_endpoint(
    req: VideoRequest,
    video_service: VideoService = Depends(get_video_service),
):
    video_path = video_service.generate_video(
        prompt=req.prompt,
        num_frames=req.num_frames,
        fps=req.fps,
        width=req.width,
        height=req.height,
        steps=req.num_inference_steps,
    )
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=video_path.name,
    )
