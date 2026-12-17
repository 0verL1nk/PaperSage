## 1. 实现

- [x] 1.1 提供者模块 `agent/tools/web_search_webrouter.py`：`WebRouter(use_environment=False)`，
  进程内共享一个 router，`data_apis=False`，映射 title/url/description
- [x] 1.2 链路注册：`keenable_search` 之后、`wikipedia_api` 之前，默认关闭
- [x] 1.3 依赖与配置：`webrouter` extra；`.env.example` 新增 `AGENT_WEB_WEBROUTER_ENABLED`

## 2. 测试与门禁

- [x] 2.1 网络无关单测：默认关、未安装 extra 时跳过、免 key 构建参数、请求参数、
  结果映射与无 URL 结果丢弃、空结果文案、router 只构建一次且跨线程共享
- [x] 2.2 失败回退到下一个提供者；链路注册顺序（keenable < webrouter < wikipedia）与默认排除
- [x] 2.3 `quality_gate.sh core` 与 `tests/unit` 目标用例通过
