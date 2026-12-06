## Why

search_web 的提供者链目前依赖 Brave（需 key）、SearXNG 公共池、Firecrawl 免费档、
可选的 You.com，以及 Wikipedia。Keenable 提供托管网页搜索（可选 API key，也支持
免 key 的公开端点），可以在不改变默认行为的前提下为链路增加一个可选提供者：
不引入任何新依赖（复用核心 httpx）、默认关闭、按既有提供者注册模式接线。

## What Changes

- 新增可选 Keenable 提供者（`AGENT_WEB_KEENABLE_ENABLED=1` 开启，默认关）：
  - 优先使用 `KEENABLE_API_KEY`，走 `POST https://api.keenable.ai/v1/search`
    （`X-API-Key`）；未设置密钥时走免 key 的
    `POST https://api.keenable.ai/v1/search/public`。
    `AGENT_KEENABLE_SEARCH_URL` 可覆盖端点。
  - 通过核心依赖 httpx 发送 JSON 请求；结果映射复用 `_format_web_results`
    （title/url/snippet）。请求携带 `X-Keenable-Title: PaperSage`，并设置
    `disable_cards: true`，避免返回次日失效的 `cards.keenable.ai` 链接。
- 注册位置：`youcom_search` 之后、`wikipedia_api` 之前；失败/无结果按既有
  链路规则落到下一个提供者（含 circuit breaker 与既有回退语义）。
- 实现拆分到独立模块 `agent/tools/web_search_keenable.py`，保持 `web_search.py`
  低于 500 行红线。

## Capabilities

### New Capabilities

无（仅扩展既有 web-search-providers 能力的提供者清单）。

### Modified Capabilities

- `web-search-providers`：新增 Keenable 可选提供者及其 opt-in 开关、keyed/keyless
  双模式与回退语义。

## Impact

- 代码：`agent/tools/web_search_keenable.py`（新）、`agent/tools/web_search.py`
  （注册）。
- 配置：`.env.example` 新增 `AGENT_WEB_KEENABLE_ENABLED` / `KEENABLE_API_KEY`。
- 测试：`tests/unit/test_web_search_keenable.py`（网络无关单测：开关/URL 矩阵、
  请求形状、错误路径、链路注册顺序与默认排除）。
- 风险：外部端点可用性/限额由链路回退与 circuit breaker 兜底；默认关闭，现有
  用户行为不变。
