"""WebRouter 网页搜索提供者（可选，独立模块拆分）"""
import logging
import threading
from typing import Any

from .utils import (
    DEFAULT_WEB_MAX_RESULTS,
    DEFAULT_WEB_TIMEOUT_SECONDS,
    _env_flag,
    _format_web_results,
)

logger = logging.getLogger(__name__)

WEBROUTER_INSTALL_HINT = "WebRouter search requires: uv sync --extra webrouter"


def _normalize_webrouter_items(response: Any) -> list[dict[str, str]]:
    """Map a WebRouter SearchResponse to the house title/url/description shape."""
    normalized: list[dict[str, str]] = []
    for result in getattr(response, "results", None) or []:
        url = str(getattr(result, "url", "") or "").strip()
        if not url:
            continue
        normalized.append(
            {
                "title": str(getattr(result, "title", "") or "").strip(),
                "url": url,
                "description": str(getattr(result, "description", "") or "").strip(),
            }
        )
    return normalized


def _build_webrouter_web_search_client():
    """WebRouter search provider.

    Opt-in only: enable with AGENT_WEB_WEBROUTER_ENABLED=1 and install the
    `webrouter` extra. Keyless: the router is built with use_environment=False,
    so it reads no provider key or setting from the environment and tries
    WebRouter's keyless providers in their order until one returns results.
    """
    if not _env_flag("AGENT_WEB_WEBROUTER_ENABLED", default=False):
        return None
    try:
        from web_router import WebRouter
    except ImportError:
        logger.warning("tool.search_web webrouter unavailable: %s", WEBROUTER_INSTALL_HINT)
        return None

    class _WebRouterWebSearch:
        def __init__(self) -> None:
            self._router: Any = None
            self._lock = threading.Lock()

        def _get_router(self) -> Any:
            # One router per process, shared across the threads search_web runs in.
            if self._router is not None:
                return self._router
            with self._lock:
                if self._router is None:
                    self._router = WebRouter(use_environment=False)
                return self._router

        def run(self, query: str) -> str:
            response = self._get_router().search(
                query,
                max_results=DEFAULT_WEB_MAX_RESULTS,
                timeout=DEFAULT_WEB_TIMEOUT_SECONDS,
                data_apis=False,
            )
            return _format_web_results(
                _normalize_webrouter_items(response),
                title_key="title",
                url_key="url",
                snippet_key="description",
            )

    return _WebRouterWebSearch()
