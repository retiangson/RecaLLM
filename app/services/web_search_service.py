from __future__ import annotations

import logging
from typing import List, Dict, Any

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class WebSearchService:
    """Wrapper around a user-provided web search proxy.

    The proxy should accept GET with params:
      q: query string
      k: top-k

    And return JSON:
    {
      "results": [
        {"title": "...", "url": "...", "snippet": "..."},
        ...
      ]
    }
    """

    def __init__(self) -> None:
        self.base_url = settings.web_search_url
        self.api_key = settings.web_search_api_key

    def is_configured(self) -> bool:
        return bool(self.base_url)

    async def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if not self.base_url:
            raise RuntimeError("Web search backend not configured.")
        params = {"q": query, "k": top_k}
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(self.base_url, params=params, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        results = data.get("results", [])
        return results[:top_k]
