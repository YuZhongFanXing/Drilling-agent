# Drilling-agent

钻井语音 Agent 的业务查询源码摘录。网页文字与语音转写共用 backend 的查询入口，按井身份、时间和数据口径，在 MQTT 快照、EISC 井记录和知识库之间选择。仓库以源码阅读和链路说明为用途。完整运行需要原项目的 backend、Pipecat、MiMo Code 以及相应数据服务和配置。

[TXT 查询总图与分支示例](docs/query-flow.txt) · [邻井密度三步查询联调样例](docs/eisc-neighbor-density.txt) · [语音术语与井名纠错 TXT 流程图](docs/asr-correction.txt) · [项目面试问答 100 题](docs/interview-qa.md)

## 语音识别后的术语与井名纠错

Pipecat 对最终转写执行本地纠错，再把纠正后的文本和待确认的井名交给业务查询入口。运行时使用预先生成的领域术语表和井名表，纠错不需要调用大模型。

| 环节 | 实现 |
| --- | --- |
| 术语词表构建 | `build_speech_terms.py` 合并客户钻井词表、人工补词和审定后的候选。MQTT 显示名、报警名、报文字段进入候选供审定。运行时对整词近音匹配检查阈值和词界，可配置加分与排除短语。例如「死纂」可纠为「司钻」，「转压成型」可以配置为保留。 |
| 井名词表构建 | `build_well_lexicon.py` 从 Excel 的井名列或 JSON 数组导入，按配置清洗空白、符号和备注，剔除删除、测试或多井混填条目，去重后生成登记井名表。 |
| 井名候选与改写 | `speech_correction.py` 使用 `asr-corrector` 检索候选，再检查完整编号、读音、词界与查询语境。原文已匹配登记井名时优先保留。逐位读数、字母、连接符和分支编号参与判断，比如「N B 幺零九零杠幺」可恢复成 `NB1090-1`。 |
| 当轮井名补充 | 开始录音时，后端在 MQTT 已连接且能确定实时来源时读取报文的「井号」，经 `turn.open.current_well` 随录音轮次传入。井表外的本井可以参与比对。候选同音并列时仍保留歧义。 |
| 追问与取数 | 对无法安全改写的候选，保留原片段并随 `well_candidates` 提交。后端核对候选登记名及原文片段。涉及查询对象时先确认井名，旁及井名则交给 Agent 结合问题判断。实际取数时，数据来源仍需核对记录归属。 |

这部分依据香橙派 Pipecat 基准 `4cc20ff64` 及当时的工作区源码和项目说明整理。源码入口依次为 `deployments/snowwolf/pipeline.py`、`speech/transcription_correction.py`、`speech/speech_correction.py`、`turns/voice_turns.py` 和 `turns/product_turn.py`，后端从 `tool_bridge.py` 的 `prepare_answer()` 进入查询。语音部分在本仓库以链路文档呈现。

## 问题会走哪条链路

| 类别 | 示例 | 选路与结果 |
| --- | --- | --- |
| 后端直答 · MQTT | 当前立管压力是多少？推荐钻压和转速是多少？前方 300 米有哪些邻井风险点？ | 规则能覆盖整句且数据可用时，直接读取实时快照、推荐模型或已收集的邻井告警。符合条件的本井设计井深和专家指令也可直答。业务正文生成使用 0 次模型调用。 |
| 后端直答 · EISC | 某口井昨天日报里的井深是多少？ | 井名、日期和所问字段满足规则时，backend 调用 EISC 查询日报，核对记录归属、日期及数值后组答。业务正文生成使用 0 次模型调用。 |
| Agent 单次查询 | 某井的设计地层有哪些？实际地层如何分布？各开次套管下深是多少？施工到哪一步了？ | 已明确目标井和范围时，Agent 通常调用一个 EISC 工具，再按技能取字段、排序或归纳。设备型号、指定日期的作业用时、指定范围的进尺趋势也可走单工具查询。常规路径由模型选工具，再由模型生成正文。 |
| Agent 综合查询 | 当前井深和设计井深分别是多少？当前钻压为什么升高？最近的邻井在 3500 米时实测钻井液密度是多少？ | backend 先提供已核实的事实。Agent 可以用已有事实组织答案，也可以按缺项补查 MQTT、EISC 或知识库。模型调用次数随工具步骤变化。 |

- **设计井深与设计地层。** 前者是单个数值，当前井的 MQTT 地质数据可提供 `designDepth`。后者是分层清单，按 EISC 工具记录里的设计底界垂深排序。
- **日报井深与日报进尺。** backend 的日报直答字段白名单为井深 `mdCurrent`、钻井液密度 `md`、漏斗粘度 `funnelViscosity`。进尺仍可由 Agent 按日报或分析工具规则查询。
- **事实与解释。** 当前钻压可作为解释背景。判断变化原因需要与所问时间和作业范围一致的工况、历史记录或其他证据。
- **邻井密度。** 先确认中心井和最近邻井。缺少日期时，可用钻头记录定位与目标井深相符的候选日期，再查该井日报，并核对深度与密度字段。找不到匹配日报时，说明能确认到哪一步。

## 入口与源码

| 环节 | 实现 |
| --- | --- |
| 网页文字、语音 | 网页文字在 [realtime.py](xbzt-backend/src/voice_gateway/realtime.py#L1666) 的 `_run_text()` 处理。语音转写经 [prepare-turn 路由](xbzt-backend/src/agent_gateway/tool_bridge.py#L267) 进入 backend，两条路径都使用 `prepare_answer()`。 |
| 查询总入口 | [tool_bridge.py](xbzt-backend/src/agent_gateway/tool_bridge.py#L414) 的 `prepare_answer()` 协调井名澄清、数据选路、快捷直答、话题门控和上下文准备。 |
| 井名与数据口径 | [source_router.py](xbzt-backend/src/agent_gateway/source_router.py#L553) 的 `resolve_sources()` 选择实时、设计、推荐、日报或知识库等来源。[well_registry.py](xbzt-backend/src/agent_gateway/well_registry.py) 处理井名规范化与匹配。 |
| MQTT | [mqtt_query.py](xbzt-backend/src/agent_gateway/mqtt_query.py#L1460) 的 `mqtt_route()` 读取快照、匹配字段并检查整句可否直答。[mqtt_fields.py](xbzt-backend/src/agent_gateway/mqtt_fields.py) 识别业务名称、别名和单位。 |
| EISC 日报 | [eisc_mcp.py](xbzt-backend/src/agent_gateway/eisc_mcp.py#L154) 的 `report_answer()` 通过 MCP 查询日报，验证井名、日期及字段。无法核实任何所问字段时，backend 可直接说明本轮未核实。 |
| 上下文与知识库 | [turn_context.py](xbzt-backend/src/agent_gateway/turn_context.py#L263) 的 `prepare_turn()` 准备问题和证据。[kb_routes.py](xbzt-backend/src/agent_gateway/kb_routes.py#L139) 提供文档检索入口。 |
| 技能与工具执行 | [EISC 查询技能](pipecat/deployments/snowwolf/agent-skills/eisc-query/SKILL.md) 和 [MQTT 查询技能](pipecat/deployments/snowwolf/agent-skills/mqtt-query/SKILL.md) 约束工具选择和业务口径。`agent_mcp_tool()` 处理 MQTT 和知识库调用。`agent_eisc_tool()` 接收 EISC 调用，由 [eisc_tools.py](xbzt-backend/src/agent_gateway/eisc_tools.py) 处理井名并转发。 [工具入口](xbzt-backend/src/agent_gateway/tool_bridge.py#L732) |
| 正文与降级 | [record_reply.mjs](pipecat/deployments/snowwolf/agent/record_reply.mjs) 可在符合条件的 MQTT 工具答复后持久化正文并跳过下一次模型调用，也处理固定拒答。[mimocode.py](xbzt-backend/src/agent_gateway/adapters/mimocode.py) 负责 MiMo Code 调用及流式正文提取。[_fallback_answer()](xbzt-backend/src/agent_gateway/tool_bridge.py#L557) 尝试从已核实的事实或资料恢复答复。 |

## 直答边界与多步查询

MQTT 直答要同时确定对象、时间和字段。对象可由明确的采集范围或唯一实时 Topic 确定，实时数据还要核对井身份、连接、时效和字段值。表达混合口径、超出缓存范围或请求解释时，后端可能为 Agent 准备部分证据。

例如，邻井告警可能逐条上报，后端先合并去重，再按当前钻头深度和给定窗口筛选。工具返回窗口是否生效、已收集数量、匹配数量和截断状态。空窗口的结论应限定到本次筛选范围。

历史会话里，口语术语含义不明时出现过反复执行 Shell、查字段资料和试工具的循环。当前技能给出常见问法的工具映射，要求字段查一次未覆盖就说明覆盖范围，同类数据只查一次。业务口径仍有歧义时，需要说明已核实的部分或请用户确认。技能提示属于 Agent 的行为约束。

## 源码范围

源码沿用原目录结构，便于对照正式实现。backend 基于香橙派当前工作区的同步快照，基准提交为 `3b251d5`，包含当时相关的工作区改动。Pipecat 基准提交为 `4cc20ff64`。技能引用的生成参考、井注册数据、部署配置和运行依赖由完整部署提供。


[语音纠错算法与源码索引](docs/asr-correction-details.md)
