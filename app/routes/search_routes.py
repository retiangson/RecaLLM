from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException

from app.models.schemas import (
    BaseResponse,
    EmbedRequest,
    UploadRequest,
    SearchRequest,
    SearchResult,
    SearchResponseData,
    WebSearchRequest,
)
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.web_search_service import WebSearchService
from app.core.config import get_settings

router = APIRouter(prefix="", tags=["search"])


def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()


def get_vector_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(dim=settings.embedding_dim)


def get_web_search_service() -> WebSearchService:
    return WebSearchService()


@router.post("/embed", response_model=BaseResponse)
async def embed(
    req: EmbedRequest,
    emb: EmbeddingService = Depends(get_embedding_service),
):
    vecs = emb.embed(req.texts)
    return BaseResponse(success=True, data={"vectors": vecs.tolist()}, error=None)


@router.post("/upload", response_model=BaseResponse)
async def upload(
    req: UploadRequest,
    emb: EmbeddingService = Depends(get_embedding_service),
    store: VectorStore = Depends(get_vector_store),
):
    vec = emb.embed([req.text])[0]
    doc = {
        "title": req.title,
        "text": req.text,
        "metadata": req.metadata or {},
    }
    doc_id = store.add(vec, doc)
    return BaseResponse(success=True, data={"id": doc_id}, error=None)


@router.post("/search", response_model=BaseResponse)
async def search(
    req: SearchRequest,
    emb: EmbeddingService = Depends(get_embedding_service),
    store: VectorStore = Depends(get_vector_store),
):
    query_vec = emb.embed([req.query])[0]
    raw_results = store.search(query_vec, req.top_k)
    results: List[SearchResult] = []
    for doc, score in raw_results:
        text = doc.get("text", "")
        snippet = text[:400]
        results.append(
            SearchResult(
                id=doc.get("id", -1),
                score=score,
                title=doc.get("title"),
                text_snippet=snippet,
                metadata=doc.get("metadata"),
            )
        )
    data = SearchResponseData(results=results)
    return BaseResponse(success=True, data=data.dict(), error=None)


@router.post("/websearch", response_model=BaseResponse)
async def websearch(
    req: WebSearchRequest,
    svc: WebSearchService = Depends(get_web_search_service),
):
    if not svc.is_configured():
        raise HTTPException(
            status_code=503, detail="Web search backend not configured (.env)"
        )
    results = await svc.search(req.query, req.top_k)
    return BaseResponse(success=True, data={"results": results}, error=None)
