from typing import Optional, List, Any, Dict
from pydantic import BaseModel, Field


class BaseResponse(BaseModel):
    success: bool
    data: Optional[Any] = None
    error: Optional[str] = None


class ChatRequest(BaseModel):
    prompt: str
    model: Optional[str] = Field(
        default=None,
        description="LLM model name under models/llm (e.g. phi3, deepseek, llama3, tinyllama)",
    )
    history: Optional[List[Dict[str, str]]] = None
    stream: bool = False


class MathRequest(BaseModel):
    problem: str
    model: Optional[str] = None
    stream: bool = False


class ResearchRequest(BaseModel):
    topic: str
    style: str = "academic"
    length: str = "medium"
    model: Optional[str] = None
    stream: bool = False


class GenerateRequest(BaseModel):
    prompt: str
    tone: Optional[str] = None
    format: Optional[str] = None
    model: Optional[str] = None
    stream: bool = False


class CodeRequest(BaseModel):
    instruction: str
    model: Optional[str] = Field(
        default=None,
        description="LLM model name to use for coding (e.g. deepseek)",
    )
    language: Optional[str] = None
    refactor: bool = False
    review: bool = False
    stream: bool = False


class ImageRequest(BaseModel):
    prompt: str
    width: int = 512
    height: int = 512
    num_inference_steps: int = 30


class VideoRequest(BaseModel):
    prompt: str
    num_frames: int = Field(default=8, ge=2, le=32)
    fps: int = Field(default=6, ge=1, le=60)
    width: int = 512
    height: int = 512
    num_inference_steps: int = 20


class EmbedRequest(BaseModel):
    texts: List[str]


class UploadRequest(BaseModel):
    text: str
    title: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=50)


class SearchResult(BaseModel):
    id: int
    score: float
    title: Optional[str] = None
    text_snippet: str
    metadata: Optional[Dict[str, Any]] = None


class SearchResponseData(BaseModel):
    results: List[SearchResult]


class WebSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


class WhisperSegment(BaseModel):
    start: float
    end: float
    text: str


class WhisperTranscription(BaseModel):
    model: str
    language: Optional[str]
    task: str
    text: str
    segments: List[WhisperSegment]
