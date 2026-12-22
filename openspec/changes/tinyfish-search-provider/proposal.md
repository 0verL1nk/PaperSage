## Why

search_web 的提供者链已有 Brave、SearXNG、Firecrawl，以及可选的 You.com 与 Keenable。
TinyFish 的 TinySearch 是面向 agent 的网页搜索 API（需 API key）。按既有可选提供者
模式接入，可以在不改变默认行为的前提下为链路再增加一个可选提供者：不引入新依赖
（复用核心 httpx）、默认关闭。

## What Changes

- 新增可选 TinyFish 提供者（`AGENT_WEB_TINYFISH_ENABLED=1` 且设置 `TINYFISH_API_KEY`
  才启用，默认关）：
  - `GET https://api.search.tinyfish.ai?query=…`，`X-API-Key` 鉴权；
    `AGENT_TINYFISH_SEARCH_URL` 可覆盖端点。
  - 接口无条数参数，单页结果由 `_format_web_results` 按 `DEFAULT_WEB_MAX_RESULTS`
    截断；不传地区与语言，结果为接口默认的美国 / 英文。
  - 查询截到接口上限 2000 字符；只保留 http(s) 链接。
  - 请求携带固定的 `X-TF-Client-Name: PaperSage`（不含用户数据），供 TinyFish
    区分来自 PaperSage 的流量。
  - 含请求头无法承载字符的 key 不启用提供者，避免 httpx 把整串 key 写进异常。
- 注册位置：`keenable_search` 之后、`wikipedia_api` 之前；失败/无结果按既有链路
  规则落到下一个提供者（含 circuit breaker 与既有回退语义）。
- 实现拆分到独立模块 `agent/tools/web_search_tinyfish.py`，`web_search.py` 保持
  低于 500 行。

## Capabilities

### New Capabilities

无（仅扩展既有 web-search-providers 能力的提供者清单）。

### Modified Capabilities

- `web-search-providers`：新增 TinyFish 可选提供者及其 opt-in 开关、必需 key 与回退语义。

## Impact

- 代码：`agent/tools/web_search_tinyfish.py`（新）、`agent/tools/web_search.py`（注册）。
- 配置：`.env.example` 新增 `AGENT_WEB_TINYFISH_ENABLED` / `TINYFISH_API_KEY`。
- 测试：`tests/unit/test_web_search_tinyfish.py`（网络无关）。
- 风险：外部端点可用性/限额由链路回退与 circuit breaker 兜底；默认关闭，现有用户行为不变。
- 回滚：去掉开关或回退本提交即可。
