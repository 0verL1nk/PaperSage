"""Keenable 网页搜索提供者（可选，独立模块拆分）"""
import logging
from typing import Any

import httpx

from .utils import (
    DEFAULT_WEB_MAX_RESULTS,
    DEFAULT_WEB_TIMEOUT_SECONDS,
    WIKIPEDIA_COMPLIANT_USER_AGENT,
    _env_flag,
    _env_value,
    _format_web_results,
    _load_secret,
)

logger = logging.getLogger(__name__)

KEENABLE_KEYED_SEARCH_URL = "https://api.keenable.ai/v1/search"
KEENABLE_KEYLESS_SEARCH_URL = "https://api.keenable.ai/v1/search/public"
KEENABLE_APP_TITLE = "PaperSage"


def _normalize_keenable_items(payload: Any) -> list[dict[str, str]]:
    """Map a Keenable search JSON body to the house title/url/description shape."""
    if not isinstance(payload, dict):
        raise RuntimeError("keenable invalid payload")
    items = payload.get("results")
    if not isinstance(items, list):
        raise RuntimeError("keenable invalid payload")
    normalized: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("snippet") or item.get("description") or "").strip()
        normalized.append({"title": title, "url": url, "description": snippet})
    return normalized


def _build_keenable_web_search_client():
    """Keenable search provider.

    Opt-in only: enable with AGENT_WEB_KEENABLE_ENABLED=1. Prefers
    KEENABLE_API_KEY (POST /v1/search with X-API-Key). Without a key, uses the
    keyless public endpoint (POST /v1/search/public). Override the URL with
    AGENT_KEENABLE_SEARCH_URL.
    """
    if not _env_flag("AGENT_WEB_KEENABLE_ENABLED", default=False):
        return None
    api_key = _load_secret("KEENABLE_API_KEY")
    default_url = KEENABLE_KEYED_SEARCH_URL if api_key else KEENABLE_KEYLESS_SEARCH_URL
    search_url = _env_value("AGENT_KEENABLE_SEARCH_URL", default=default_url)

    class _KeenableWebSearch:
        def __init__(self, key: str, url: str) -> None:
            self.api_key = key
            self.search_url = url

        def run(self, query: str) -> str:
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": WIKIPEDIA_COMPLIANT_USER_AGENT,
                "X-Keenable-Title": KEENABLE_APP_TITLE,
            }
            if self.api_key:
                headers["X-API-Key"] = self.api_key
            response = httpx.post(
                self.search_url,
                json={
                    "query": query,
                    "max_results": DEFAULT_WEB_MAX_RESULTS,
                    "disable_cards": True,
                },
                headers=headers,
                timeout=DEFAULT_WEB_TIMEOUT_SECONDS,
            )
            if response.status_code >= 400:
                raise RuntimeError(f"keenable status={response.status_code}")
            try:
                payload = response.json()
            except ValueError:
                raise RuntimeError("keenable invalid payload") from None
            items = _normalize_keenable_items(payload)
            return _format_web_results(
                items,
                title_key="title",
                url_key="url",
                snippet_key="description",
            )

    return _KeenableWebSearch(api_key, search_url)
