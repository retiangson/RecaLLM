from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.models.schemas import (
    BaseResponse,
    ChatRequest,
    MathRequest,
    ResearchRequest,
    GenerateRequest,
    CodeRequest,
)
from app.services.llm_service import LLMService

router = APIRouter(prefix="", tags=["llm"])


def get_llm_service() -> LLMService:
    return LLMService()


@router.post("/chat", response_model=BaseResponse)
async def chat(req: ChatRequest, llm: LLMService = Depends(get_llm_service)):
    result = llm.chat(req.prompt, model=req.model, stream=req.stream)
    if req.stream and not isinstance(result, str):
        return StreamingResponse(result, media_type="text/plain")
    return BaseResponse(success=True, data={"answer": result}, error=None)


@router.post("/math", response_model=BaseResponse)
async def math(req: MathRequest, llm: LLMService = Depends(get_llm_service)):
    result = llm.math(req.problem, model=req.model, stream=req.stream)
    if req.stream and not isinstance(result, str):
        return StreamingResponse(result, media_type="text/plain")
    return BaseResponse(success=True, data={"answer": result}, error=None)


@router.post("/research", response_model=BaseResponse)
async def research(req: ResearchRequest, llm: LLMService = Depends(get_llm_service)):
    result = llm.research(
        topic=req.topic,
        style=req.style,
        length=req.length,
        model=req.model,
        stream=req.stream,
    )
    if req.stream and not isinstance(result, str):
        return StreamingResponse(result, media_type="text/plain")
    return BaseResponse(success=True, data={"answer": result}, error=None)


@router.post("/generate", response_model=BaseResponse)
async def generate(req: GenerateRequest, llm: LLMService = Depends(get_llm_service)):
    result = llm.generate(
        prompt=req.prompt,
        tone=req.tone,
        fmt=req.format,
        model=req.model,
        stream=req.stream,
    )
    if req.stream and not isinstance(result, str):
        return StreamingResponse(result, media_type="text/plain")
    return BaseResponse(success=True, data={"answer": result}, error=None)


@router.post("/code", response_model=BaseResponse)
async def code(req: CodeRequest, llm: LLMService = Depends(get_llm_service)):
    result = llm.code(
        instruction=req.instruction,
        language=req.language,
        refactor=req.refactor,
        review=req.review,
        model=req.model,
        stream=req.stream,
    )
    if req.stream and not isinstance(result, str):
        return StreamingResponse(result, media_type="text/plain")
    return BaseResponse(success=True, data={"answer": result}, error=None)


@router.get("/models", response_model=BaseResponse)
async def list_models(llm: LLMService = Depends(get_llm_service)):
    models = llm.list_models()
    return BaseResponse(success=True, data={"models": models}, error=None)
