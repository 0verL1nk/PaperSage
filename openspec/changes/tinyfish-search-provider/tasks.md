## 1. 实现

- [x] 1.1 提供者模块 `agent/tools/web_search_tinyfish.py`：GET 端点，映射 title/url/snippet，
  携带 X-API-Key 与 X-TF-Client-Name，查询截到 2000 字符，只保留 http(s) 链接
- [x] 1.2 链路注册：`keenable_search` 之后、`wikipedia_api` 之前，默认关闭
- [x] 1.3 配置：`.env.example` 新增 `AGENT_WEB_TINYFISH_ENABLED` / `TINYFISH_API_KEY`；
  `AGENT_TINYFISH_SEARCH_URL` 端点覆盖

## 2. 测试与门禁

- [x] 2.1 网络无关单测：开关矩阵（默认关、缺 key、非法 key、正常）、请求形状、
  错误路径（状态码 / results 缺失 / 非 JSON）、空结果文案、非 http(s) 链接过滤
- [x] 2.2 链路注册顺序（keenable < tinyfish < wikipedia）与默认排除
- [x] 2.3 `quality_gate.sh core` 与 `tests/unit` 目标用例通过
