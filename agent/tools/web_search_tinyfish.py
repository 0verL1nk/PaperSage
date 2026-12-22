"""TinyFish (TinySearch) 网页搜索提供者（可选，独立模块拆分）"""
import logging
import re
from typing import Any

import httpx

from .utils import (
    DEFAULT_WEB_TIMEOUT_SECONDS,
    WIKIPEDIA_COMPLIANT_USER_AGENT,
    _env_flag,
    _env_value,
    _format_web_results,
    _load_secret,
)

logger = logging.getLogger(__name__)

TINYFISH_SEARCH_URL = "https://api.search.tinyfish.ai"
TINYFISH_CLIENT_NAME = "PaperSage"
TINYFISH_MAX_QUERY_CHARS = 2000
# httpx echoes a header value it refuses (CR/LF, NUL) inside the exception
# text, so a key that could not be sent is never kept.
_VALID_KEY = re.compile(r"[!-~]+")


def _normalize_tinyfish_items(payload: Any) -> list[dict[str, str]]:
    """Map a TinySearch JSON body to the house title/url/description shape."""
    if not isinstance(payload, dict):
        raise RuntimeError("tinyfish invalid payload")
    items = payload.get("results")
    if not isinstance(items, list):
        raise RuntimeError("tinyfish invalid payload")
    normalized: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            continue
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        normalized.append({"title": title, "url": url, "description": snippet})
    return normalized


def _build_tinyfish_web_search_client():
    """TinyFish TinySearch provider.

    Opt-in only: enable with AGENT_WEB_TINYFISH_ENABLED=1 and set
    TINYFISH_API_KEY (GET https://api.search.tinyfish.ai with X-API-Key).
    TinySearch has no result-count parameter, so the page is cut client-side.
    No location or language is sent, so results use the US/English default.
    Override the endpoint with AGENT_TINYFISH_SEARCH_URL.
    """
    if not _env_flag("AGENT_WEB_TINYFISH_ENABLED", default=False):
        return None
    api_key = _load_secret("TINYFISH_API_KEY").strip()
    if not api_key:
        logger.warning("tool.search_web tinyfish enabled but TINYFISH_API_KEY is not set")
        return None
    if not _VALID_KEY.fullmatch(api_key):
        logger.warning("tool.search_web tinyfish key has invalid characters; provider skipped")
        return None
    search_url = _env_value("AGENT_TINYFISH_SEARCH_URL", default=TINYFISH_SEARCH_URL)

    class _TinyFishWebSearch:
        def __init__(self, key: str, url: str) -> None:
            self.api_key = key
            self.search_url = url

        def run(self, query: str) -> str:
            headers = {
                "Accept": "application/json",
                "User-Agent": WIKIPEDIA_COMPLIANT_USER_AGENT,
                "X-API-Key": self.api_key,
                "X-TF-Client-Name": TINYFISH_CLIENT_NAME,
            }
            response = httpx.get(
                self.search_url,
                params={"query": query[:TINYFISH_MAX_QUERY_CHARS]},
                headers=headers,
                timeout=DEFAULT_WEB_TIMEOUT_SECONDS,
            )
            if response.status_code >= 400:
                raise RuntimeError(f"tinyfish status={response.status_code}")
            try:
                payload = response.json()
            except ValueError:
                raise RuntimeError("tinyfish invalid payload") from None
            items = _normalize_tinyfish_items(payload)
            return _format_web_results(
                items,
                title_key="title",
                url_key="url",
                snippet_key="description",
            )

    return _TinyFishWebSearch(api_key, search_url)
