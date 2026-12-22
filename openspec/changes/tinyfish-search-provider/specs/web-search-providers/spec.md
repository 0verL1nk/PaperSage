## ADDED Requirements

### Requirement: TinyFish search provider

系统必须支持TinyFish作为可选Web搜索提供者（默认关闭，显式开启且需 API key）。

#### Scenario: 默认关闭
- **WHEN** AGENT_WEB_TINYFISH_ENABLED未设置
- **THEN** 系统不初始化TinyFish提供者，提供者链与引入前一致

#### Scenario: 开启但无 key
- **WHEN** AGENT_WEB_TINYFISH_ENABLED=1且TINYFISH_API_KEY未设置或含非法字符
- **THEN** 系统不初始化TinyFish提供者并记录一条不含 key 的告警

#### Scenario: 认证模式
- **WHEN** AGENT_WEB_TINYFISH_ENABLED=1且TINYFISH_API_KEY已设置
- **THEN** 系统初始化TinyFish提供者，请求携带X-API-Key与X-TF-Client-Name头

#### Scenario: 提供者失败回退
- **WHEN** TinyFish请求失败、返回错误或无结果
- **THEN** 系统按优先级尝试下一个提供者（Wikipedia及之后）
