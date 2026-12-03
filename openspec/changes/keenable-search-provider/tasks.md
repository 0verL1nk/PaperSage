## 1. 实现

- [x] 1.1 提供者模块 `agent/tools/web_search_keenable.py`：POST /v1/search 或
  /v1/search/public，映射 title/url/snippet，携带 X-Keenable-Title，
  disable_cards: true
- [x] 1.2 链路注册：`youcom_search` 之后、`wikipedia_api` 之前，默认关闭
- [x] 1.3 配置：`.env.example` 新增 `AGENT_WEB_KEENABLE_ENABLED` / `KEENABLE_API_KEY`；
  `AGENT_KEENABLE_SEARCH_URL` 端点覆盖

## 2. 测试与门禁

- [x] 2.1 网络无关单测：开关/URL 矩阵（默认关、keyless、keyed）、请求形状
  （query/max_results/disable_cards、X-API-Key / X-Keenable-Title）、
  错误路径（状态码 / results 缺失）、空结果文案
- [x] 2.2 链路注册顺序（youcom < keenable < wikipedia）与默认排除
- [x] 2.3 `quality_gate.sh core`（repository_guard / ruff / ty）与
  `tests/unit` 目标用例通过
