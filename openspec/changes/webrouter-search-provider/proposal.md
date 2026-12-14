## Why

search_web 的提供者链已有多个免 key 或可选的提供者。WebRouter 是一个开源 Python
库，按自身顺序尝试多个免 key 搜索服务，直到有一个返回结果；它可以作为一个可选
提供者加入链路，不改变默认行为：默认关闭、可选依赖（`webrouter` extra）、按既有
提供者注册模式接线。

## What Changes

- 新增可选 WebRouter 提供者（`AGENT_WEB_WEBROUTER_ENABLED=1` 开启，默认关）：
  - 需安装 `uv sync --extra webrouter`；未安装时记录一次警告并跳过，链路不变。
  - 以 `WebRouter(use_environment=False)` 构建：不读取环境中的任何提供者密钥或
    设置（`.env` 中为其他提供者设置的 key 不会被使用或发送）。
  - 每个进程只构建一个 router，在 search_web 的工作线程之间共享。
  - `router.search(query, max_results=5, timeout=8, data_apis=False)`；结果映射
    复用 `_format_web_results`（title/url/description），丢弃无 URL 的结果。
- 注册位置：`keenable_search` 之后、`wikipedia_api` 之前；失败/无结果按既有
  链路规则落到下一个提供者（含 circuit breaker 与既有回退语义）。
- 实现拆分到独立模块 `agent/tools/web_search_webrouter.py`，保持 `web_search.py`
  低于 500 行红线。

## Capabilities

### New Capabilities

无（仅扩展既有 web-search-providers 能力的提供者清单）。

### Modified Capabilities

- `web-search-providers`：新增 WebRouter 可选提供者及其 opt-in 开关、免 key 与
  回退语义。

## Impact

- 代码：`agent/tools/web_search_webrouter.py`（新）、`agent/tools/web_search.py`
  （注册）。
- 依赖：`pyproject.toml` 新增可选 extra `webrouter = ["webrouter>=0.18,<0.19"]`；
  核心依赖不变。
- 配置：`.env.example` 新增 `AGENT_WEB_WEBROUTER_ENABLED`。
- 测试：`tests/unit/test_web_search_webrouter.py`（网络无关单测）。
- 隐私：开启后，查询会发送给 WebRouter 依次尝试的每个提供者。
