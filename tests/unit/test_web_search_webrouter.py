import sys
import threading
import types
from types import SimpleNamespace
from typing import Any

import pytest

from agent.tools import web_search, web_search_webrouter
from agent.tools.utils import DEFAULT_WEB_MAX_RESULTS, DEFAULT_WEB_TIMEOUT_SECONDS


def _reset_clients(monkeypatch) -> None:
    monkeypatch.setattr(web_search, "_web_search_clients", None)


RESULTS = [
    SimpleNamespace(
        url="https://arxiv.org/abs/2310.11511",
        title="Self-RAG paper",
        description="Self-reflective retrieval-augmented generation.",
    ),
    SimpleNamespace(url="", title="No URL", description="dropped"),
]


def _install_fake_webrouter(monkeypatch, *, results=None, error=None) -> dict[str, Any]:
    captured: dict[str, Any] = {"inits": [], "searches": []}

    class FakeWebRouter:
        def __init__(self, *args, **kwargs):
            captured["inits"].append(kwargs)

        def search(self, query, **kwargs):
            captured["searches"].append((query, kwargs))
            if error is not None:
                raise error
            return SimpleNamespace(provider="fake", results=list(results or []))

    module = types.ModuleType("web_router")
    module.WebRouter = FakeWebRouter
    monkeypatch.setitem(sys.modules, "web_router", module)
    return captured


def _build_client(monkeypatch) -> Any:
    monkeypatch.setenv("AGENT_WEB_WEBROUTER_ENABLED", "1")
    return web_search_webrouter._build_webrouter_web_search_client()


def test_webrouter_client_disabled_by_default(monkeypatch):
    monkeypatch.delenv("AGENT_WEB_WEBROUTER_ENABLED", raising=False)
    _install_fake_webrouter(monkeypatch)

    assert web_search_webrouter._build_webrouter_web_search_client() is None


def test_webrouter_client_skipped_when_extra_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "web_router", None)

    assert _build_client(monkeypatch) is None


def test_webrouter_run_is_keyless_and_maps_results(monkeypatch):
    captured = _install_fake_webrouter(monkeypatch, results=RESULTS)
    client = _build_client(monkeypatch)

    output = client.run("Self-RAG")

    assert captured["inits"] == [{"use_environment": False}]
    assert captured["searches"] == [
        (
            "Self-RAG",
            {
                "max_results": DEFAULT_WEB_MAX_RESULTS,
                "timeout": DEFAULT_WEB_TIMEOUT_SECONDS,
                "data_apis": False,
            },
        )
    ]
    assert "Self-RAG paper" in output
    assert "https://arxiv.org/abs/2310.11511" in output
    assert "Self-reflective retrieval-augmented generation." in output
    assert "No URL" not in output


def test_webrouter_router_is_built_once_and_shared_across_threads(monkeypatch):
    captured = _install_fake_webrouter(monkeypatch, results=RESULTS)
    client = _build_client(monkeypatch)

    threads = [threading.Thread(target=client.run, args=(f"q{i}",)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(captured["inits"]) == 1
    assert len(captured["searches"]) == 4


def test_webrouter_run_returns_no_results_message_for_empty_results(monkeypatch):
    _install_fake_webrouter(monkeypatch, results=[])
    client = _build_client(monkeypatch)

    assert client.run("Self-RAG") == "No web search results found."


def test_webrouter_error_falls_through_to_next_provider(monkeypatch):
    _reset_clients(monkeypatch)
    _install_fake_webrouter(monkeypatch, error=RuntimeError("all providers failed"))
    client = _build_client(monkeypatch)
    wikipedia = SimpleNamespace(run=lambda query: "1. Wikipedia result")
    monkeypatch.setattr(
        web_search,
        "_web_search_clients",
        [
            ("webrouter_search", web_search._CircuitBreakerProvider("webrouter_search", client)),
            ("wikipedia_api", web_search._CircuitBreakerProvider("wikipedia_api", wikipedia)),
        ],
    )
    monkeypatch.setenv("AGENT_WEB_SEARCH_PROVIDER", "auto")

    provider, text, error = web_search._run_web_search_internal("Self-RAG")

    assert (provider, text, error) == ("wikipedia_api", "1. Wikipedia result", None)


def test_provider_chain_includes_webrouter_after_keenable_when_enabled(monkeypatch):
    _reset_clients(monkeypatch)
    _install_fake_webrouter(monkeypatch)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_WEB_KEENABLE_ENABLED", "1")
    monkeypatch.setenv("AGENT_WEB_WEBROUTER_ENABLED", "1")

    try:
        clients = web_search._ensure_web_search_clients()
    finally:
        _reset_clients(monkeypatch)

    names = [name for name, _client in clients]
    assert names.index("keenable_search") < names.index("webrouter_search")
    assert names.index("webrouter_search") < names.index("wikipedia_api")


def test_provider_chain_excludes_webrouter_by_default(monkeypatch):
    _reset_clients(monkeypatch)
    _install_fake_webrouter(monkeypatch)
    monkeypatch.delenv("AGENT_WEB_WEBROUTER_ENABLED", raising=False)

    try:
        clients = web_search._ensure_web_search_clients()
    finally:
        _reset_clients(monkeypatch)

    names = [name for name, _client in clients]
    assert "webrouter_search" not in names


def test_real_router_ignores_provider_keys_in_the_environment(monkeypatch):
    """Keys set for other tools must not reach WebRouter's providers."""
    web_router = pytest.importorskip("web_router")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-fake-key")
    monkeypatch.setenv("NIMBLE_API_KEY", "nimble-fake-key")
    monkeypatch.setitem(sys.modules, "web_router", web_router)
    client = _build_client(monkeypatch)

    router = client._get_router()

    assert router.use_environment is False
