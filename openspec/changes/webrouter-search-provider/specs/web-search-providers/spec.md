## ADDED Requirements

### Requirement: WebRouter search provider

系统必须支持WebRouter作为可选Web搜索提供者（默认关闭，显式开启，免 key）。

#### Scenario: 默认关闭
- **WHEN** AGENT_WEB_WEBROUTER_ENABLED未设置
- **THEN** 系统不初始化WebRouter提供者，提供者链与引入前一致

#### Scenario: 未安装可选依赖
- **WHEN** AGENT_WEB_WEBROUTER_ENABLED=1但未安装webrouter extra
- **THEN** 系统记录警告并跳过WebRouter提供者，提供者链与引入前一致

#### Scenario: 免 key 开启
- **WHEN** AGENT_WEB_WEBROUTER_ENABLED=1且已安装webrouter extra
- **THEN** 系统以use_environment=False构建WebRouter并注册到提供者链，环境中的提供者密钥不被读取

#### Scenario: 提供者失败回退
- **WHEN** WebRouter请求失败或无结果
- **THEN** 系统按优先级尝试下一个提供者（Wikipedia及之后）
