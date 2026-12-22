import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from agent.tools import web_search, web_search_keenable, web_search_tinyfish


def _reset_clients(monkeypatch) -> None:
    monkeypatch.setattr(web_search, "_web_search_clients", None)


def _json_response(payload: Any, status_code: int = 200) -> SimpleNamespace:
    return SimpleNamespace(status_code=status_code, headers={}, text=json.dumps(payload), json=lambda: payload)


WEB_ITEMS = [
    {
        "position": 1,
        "site_name": "arxiv.org",
        "title": "Self-RAG paper",
        "url": "https://arxiv.org/abs/2310.11511",
        "snippet": "Self-reflective retrieval-augmented generation.",
        "date": "Oct 17, 2023",
    }
]


def _build_client(monkeypatch, *, api_key: str = "tf-test-key") -> Any:
    monkeypatch.setenv("AGENT_WEB_TINYFISH_ENABLED", "1")
    monkeypatch.setattr(web_search_tinyfish, "_load_secret", lambda name: api_key)
    return web_search_tinyfish._build_tinyfish_web_search_client()


def test_tinyfish_client_disabled_by_default(monkeypatch):
    monkeypatch.delenv("AGENT_WEB_TINYFISH_ENABLED", raising=False)
    monkeypatch.setattr(web_search_tinyfish, "_load_secret", lambda name: "tf-test-key")

    assert web_search_tinyfish._build_tinyfish_web_search_client() is None


@pytest.mark.parametrize("api_key", ["", "   ", "tf-se\ncret", "tf-séc"])
def test_tinyfish_client_skipped_without_usable_key(monkeypatch, caplog, api_key):
    with caplog.at_level(logging.WARNING):
        client = _build_client(monkeypatch, api_key=api_key)

    assert client is None
    assert "cret" not in caplog.text and "séc" not in caplog.text


def test_tinyfish_client_strips_key_and_honors_endpoint_override(monkeypatch):
    monkeypatch.setenv("AGENT_TINYFISH_SEARCH_URL", "http://localhost:9/")

    client = _build_client(monkeypatch, api_key=" tf-test-key\n")

    assert client.api_key == "tf-test-key"
    assert client.search_url == "http://localhost:9/"


def test_tinyfish_run_sends_get_request_and_maps_results(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured.update(url=url, params=params, headers=headers, timeout=timeout)
        return _json_response({"query": "Self-RAG", "results": WEB_ITEMS})

    monkeypatch.setattr(web_search_tinyfish.httpx, "get", fake_get)
    client = _build_client(monkeypatch)

    output = client.run("Self-RAG")

    assert captured["url"] == web_search_tinyfish.TINYFISH_SEARCH_URL
    assert captured["params"] == {"query": "Self-RAG"}
    assert captured["headers"]["X-API-Key"] == "tf-test-key"
    assert captured["headers"]["X-TF-Client-Name"] == "PaperSage"
    assert "Self-RAG paper" in output
    assert "https://arxiv.org/abs/2310.11511" in output
    assert "Self-reflective retrieval-augmented generation." in output


def test_tinyfish_run_cuts_query_to_api_limit(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured["params"] = params
        return _json_response({"results": WEB_ITEMS})

    monkeypatch.setattr(web_search_tinyfish.httpx, "get", fake_get)
    client = _build_client(monkeypatch)

    client.run("x" * 2500)

    assert len(captured["params"]["query"]) == 2000


def test_tinyfish_run_drops_items_without_http_url(monkeypatch):
    items = [
        {"title": "No url"},
        {"title": "Script", "url": "javascript:alert(1)"},
        None,
        {"title": None, "url": "https://ok.example/", "snippet": None},
    ]
    monkeypatch.setattr(
        web_search_tinyfish.httpx, "get", lambda *a, **k: _json_response({"results": items})
    )
    client = _build_client(monkeypatch)

    output = client.run("q")

    assert "https://ok.example/" in output
    assert "javascript:" not in output
    assert "No url" not in output


@pytest.mark.parametrize("status", [400, 401, 402, 403, 429, 500])
def test_tinyfish_run_raises_on_error_status_without_key(monkeypatch, status):
    body = {"error": {"code": "X", "message": "tf-test-key echoed"}}
    monkeypatch.setattr(
        web_search_tinyfish.httpx, "get", lambda *a, **k: _json_response(body, status_code=status)
    )
    client = _build_client(monkeypatch)

    with pytest.raises(RuntimeError) as exc:
        client.run("q")

    assert str(exc.value) == f"tinyfish status={status}"


@pytest.mark.parametrize("payload", [{"ok": True}, {"results": None}, ["not", "a", "dict"]])
def test_tinyfish_run_raises_when_results_missing(monkeypatch, payload):
    monkeypatch.setattr(web_search_tinyfish.httpx, "get", lambda *a, **k: _json_response(payload))
    client = _build_client(monkeypatch)

    with pytest.raises(RuntimeError, match="tinyfish invalid payload"):
        client.run("q")


def test_tinyfish_run_raises_on_non_json_body(monkeypatch):
    def bad_json():
        raise ValueError("Expecting value")

    response = SimpleNamespace(status_code=200, headers={}, text="<html>", json=bad_json)
    monkeypatch.setattr(web_search_tinyfish.httpx, "get", lambda *a, **k: response)
    client = _build_client(monkeypatch)

    with pytest.raises(RuntimeError, match="tinyfish invalid payload"):
        client.run("q")


def test_tinyfish_run_returns_no_results_message_for_empty_items(monkeypatch):
    monkeypatch.setattr(web_search_tinyfish.httpx, "get", lambda *a, **k: _json_response({"results": []}))
    client = _build_client(monkeypatch)

    assert client.run("q") == "No web search results found."


def test_provider_chain_includes_tinyfish_after_keenable_when_enabled(monkeypatch):
    _reset_clients(monkeypatch)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_WEB_KEENABLE_ENABLED", "1")
    monkeypatch.setattr(web_search_keenable, "_load_secret", lambda name: "")
    monkeypatch.setenv("AGENT_WEB_TINYFISH_ENABLED", "1")
    monkeypatch.setattr(web_search_tinyfish, "_load_secret", lambda name: "tf-test-key")

    try:
        clients = web_search._ensure_web_search_clients()
    finally:
        _reset_clients(monkeypatch)

    names = [name for name, _client in clients]
    assert names.index("keenable_search") < names.index("tinyfish_search")
    assert names.index("tinyfish_search") < names.index("wikipedia_api")


def test_provider_chain_excludes_tinyfish_by_default(monkeypatch):
    _reset_clients(monkeypatch)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_WEB_TINYFISH_ENABLED", raising=False)
    monkeypatch.setattr(web_search_tinyfish, "_load_secret", lambda name: "tf-test-key")

    try:
        clients = web_search._ensure_web_search_clients()
    finally:
        _reset_clients(monkeypatch)

    assert "tinyfish_search" not in [name for name, _client in clients]
