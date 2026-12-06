import json
from types import SimpleNamespace
from typing import Any

from agent.tools import web_search, web_search_keenable
from agent.tools.utils import DEFAULT_WEB_MAX_RESULTS


def _reset_clients(monkeypatch) -> None:
    monkeypatch.setattr(web_search, "_web_search_clients", None)


def _json_response(payload: dict, status_code: int = 200) -> SimpleNamespace:
    return SimpleNamespace(status_code=status_code, headers={}, text=json.dumps(payload), json=lambda: payload)


WEB_ITEMS = [
    {
        "title": "Self-RAG paper",
        "url": "https://arxiv.org/abs/2310.11511",
        "snippet": "Self-reflective retrieval-augmented generation.",
    }
]


def _build_client(monkeypatch, *, api_key: str = "") -> Any:
    monkeypatch.setenv("AGENT_WEB_KEENABLE_ENABLED", "1")
    monkeypatch.setattr(web_search_keenable, "_load_secret", lambda name: api_key)
    return web_search_keenable._build_keenable_web_search_client()


def test_keenable_client_disabled_by_default(monkeypatch):
    monkeypatch.delenv("AGENT_WEB_KEENABLE_ENABLED", raising=False)

    assert web_search_keenable._build_keenable_web_search_client() is None


def test_keenable_client_enabled_keyless_without_key(monkeypatch):
    client = _build_client(monkeypatch)

    assert client is not None
    assert client.api_key == ""
    assert client.search_url == web_search_keenable.KEENABLE_KEYLESS_SEARCH_URL


def test_keenable_client_keyed_url_when_key_configured(monkeypatch):
    client = _build_client(monkeypatch, api_key="kee-test-key")

    assert client is not None
    assert client.api_key == "kee-test-key"
    assert client.search_url == web_search_keenable.KEENABLE_KEYED_SEARCH_URL


def test_keenable_client_honors_endpoint_override(monkeypatch):
    monkeypatch.setenv("AGENT_KEENABLE_SEARCH_URL", "http://localhost:9/v1/search")

    client = _build_client(monkeypatch)

    assert client.search_url == "http://localhost:9/v1/search"


def test_keenable_run_posts_keyed_request_and_maps_results(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        captured["timeout"] = timeout
        return _json_response({"results": WEB_ITEMS})

    monkeypatch.setattr(web_search_keenable.httpx, "post", fake_post)
    client = _build_client(monkeypatch, api_key="kee-test-key")

    output = client.run("Self-RAG")

    assert captured["url"] == web_search_keenable.KEENABLE_KEYED_SEARCH_URL
    assert captured["json"] == {
        "query": "Self-RAG",
        "max_results": DEFAULT_WEB_MAX_RESULTS,
        "disable_cards": True,
    }
    assert captured["headers"]["X-API-Key"] == "kee-test-key"
    assert captured["headers"]["X-Keenable-Title"] == "PaperSage"
    assert "Self-RAG paper" in output
    assert "https://arxiv.org/abs/2310.11511" in output
    assert "Self-reflective retrieval-augmented generation." in output


def test_keenable_run_omits_api_key_header_when_keyless(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        return _json_response({"results": WEB_ITEMS})

    monkeypatch.setattr(web_search_keenable.httpx, "post", fake_post)
    client = _build_client(monkeypatch)

    client.run("Self-RAG")

    assert captured["url"] == web_search_keenable.KEENABLE_KEYLESS_SEARCH_URL
    assert "X-API-Key" not in captured["headers"]
    assert captured["headers"]["X-Keenable-Title"] == "PaperSage"


def test_keenable_run_raises_on_error_status(monkeypatch):
    def fake_post(url, json=None, headers=None, timeout=None):
        return _json_response({"error": "nope"}, status_code=401)

    monkeypatch.setattr(web_search_keenable.httpx, "post", fake_post)
    client = _build_client(monkeypatch, api_key="kee-test-key")

    try:
        client.run("Self-RAG")
    except RuntimeError as exc:
        assert "keenable status=401" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_keenable_run_raises_when_results_missing(monkeypatch):
    def fake_post(url, json=None, headers=None, timeout=None):
        return _json_response({"ok": True})

    monkeypatch.setattr(web_search_keenable.httpx, "post", fake_post)
    client = _build_client(monkeypatch)

    try:
        client.run("Self-RAG")
    except RuntimeError as exc:
        assert "keenable invalid payload" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_keenable_run_returns_no_results_message_for_empty_items(monkeypatch):
    def fake_post(url, json=None, headers=None, timeout=None):
        return _json_response({"results": []})

    monkeypatch.setattr(web_search_keenable.httpx, "post", fake_post)
    client = _build_client(monkeypatch)

    assert client.run("Self-RAG") == "No web search results found."


def test_provider_chain_includes_keenable_after_youcom_when_enabled(monkeypatch):
    _reset_clients(monkeypatch)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_WEB_YOUCOM_ENABLED", "1")
    monkeypatch.setenv("AGENT_WEB_KEENABLE_ENABLED", "1")
    monkeypatch.setattr(web_search_keenable, "_load_secret", lambda name: "")

    try:
        clients = web_search._ensure_web_search_clients()
    finally:
        _reset_clients(monkeypatch)

    names = [name for name, _client in clients]
    assert "keenable_search" in names
    assert names.index("youcom_search") < names.index("keenable_search")
    assert names.index("keenable_search") < names.index("wikipedia_api")


def test_provider_chain_excludes_keenable_by_default(monkeypatch):
    _reset_clients(monkeypatch)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_WEB_KEENABLE_ENABLED", raising=False)

    try:
        clients = web_search._ensure_web_search_clients()
    finally:
        _reset_clients(monkeypatch)

    names = [name for name, _client in clients]
    assert "keenable_search" not in names
