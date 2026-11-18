# EvoCore (`evo-core`)

使用 `config.default.yaml` 时，一个 agent 负责研究和实验代码。它可以自由查文献、编辑文件、运行实验、回看证据或结束。每次提交只冻结该实验用到的文件和输入。Harness 执行、校验并保存结果，agent 可以根据每次结果决定是否继续、修改代码或改变方向。最终答复满足证据要求时，harness 会归档报告并导出 ZIP。

- `find_papers`、`read_paper` 用于搜索和阅读。`focus_query` 按研究问题定位段落，普通阅读支持分页。Harness 自动保留实际返回的段落、位置和来源 ID。阅读改变了判断或下一步时，用 `record_note` 记录发现、含义和对应来源。
- `search_text` 在工作区或归档文本中定位原句，返回行号、字符位置和固定内容版本的引用。把引用和 `read_offset` 传给 `read_evidence`，再用 `record_note(document_ref=...)` 关联解读，后续可直接查看笔记和已读区间。
- `ls`、`read_file`、`write_file`、`edit_file` 用于在同一个工作区实现和迭代。
- `run_experiment` 提交一次科研实验，需明确问题、对照和计划测量的指标。Harness 将规格、冻结输入、状态、指标和校验记录持久化在实验账本中。每次正式提交占一个实验名额，已运行的失败实验同样保留。可附独立校验脚本，也可用 `verify_experiment` 校验已有结果。后台实验可通过 `wait_for_evidence` 等结果。
- `run_diagnostic` 负责环境探测、设置、测试和调试。它使用同一个 Python 解释器，在单独工作目录运行，记录退出状态、源码、日志和输出，受单次超时和整轮预算约束。失败回执会提取异常位置、缺少的模块、解释器、工作目录和原始日志引用。诊断记录保存在运行目录的 `system/engineering/`，可从 `read_evidence` 查看，不占科研实验名额。
- `record_note`、`read_evidence` 用于写研究笔记、读实验产物及检索项目记忆。设 `scope=project` 并附上证据引用可保存跨运行发现。相关研究复用同一 `--workspace` 并使用各自的 `--run-dir`；继续同一次运行时复用原工作区和运行目录并传入 `--resume`。

单 agent 将长输出单独归档。达到上下文阈值后，先清理旧工具输出，再按需要压缩较早的对话。压缩保留课题、工作摘要和最近完整交互，并刷新进度索引。原文按内容哈希持久化，用 `read_evidence(reference, offset, max_chars)` 分页读取；读实验产物时可同时传 `file_path`。长期判断和科研结论保存在有证据引用的笔记中。

打开论文或通过 `read_evidence(reference="workspace:notes.txt", view="overview")` 查看长文本，会得到可复用的 `document_ref`。阅读概览显示未读、已读区间、下一个未读位置和已有笔记。用 `record_note(kind="document", document_ref=..., text=...)` 附笔记，必要时用 `refs` 链接具体段落。再打开已读文档时默认看概览；传 `view="content"` 可明确重读指定原文。带证据引用并保存为 `scope="project"` 的关联笔记也会在同一工作区的相关研究中显示。工作区文件按内容版本关联笔记。

单 agent 启动和续跑时从账本生成 `progress_index.json`，列出当前问题、实验名额、最近校验结果、未完成实验、诊断和笔记引用。每次工具调用的准备与结果保存在运行目录的 `tool_receipts/`。持相同工作区和运行目录用 `--resume`，harness 会接回中断前已保存的结果，并按请求键查找已经提交的实验。缺少回执和可核对记录的操作会标为未确认，交由 agent 查看现状后决定下一步。

已有配置和 MCP 客户端可以继续使用原有工具。需要从 CLI 调试原工具时，在配置中设置 `researcher_tools: legacy`。

默认启用文献、笔记、实验、上下文和追踪五个原生模块。更换实现只需修改对应工厂配置。原有 Coder 模块可通过 `researcher_tools: focused` 或 `legacy` 的配置启用。模块边界、替换示例和旧数据迁移见 [模块替换指南](docs/MODULE_REPLACEMENT.md)。

模块的能力声明、输入/输出 Schema、身份、权限、后台任务与数据引用，见 [模块契约 v1](docs/MODULE_CONTRACTS.md)。可运行的新模块示例为 `modules/example_catalog.py`，配置见 `examples/native_modules.yaml`。

模块框架、替换配置、研究员/Coder 边界及第一版本地实现，见 [可插拔模块](docs/PLUGGABLE_MODULES.md)。默认配置启用代码版本审阅后执行；科研顺序保持自主。研究员给出最终答复即结束，不设置独立 LLM 最终评审或自动返工；本地检查仅记录问题，`acceptance="not_reviewed"` 不代表科学结论已获批准。

`evo-core` 是从 **EvoScientist v0.4.3** 精炼重构并升级而成的**现象驱动、证据可追溯、支持人机双 Agent 协同的极简自主科研系统**：

- **极简核心内核 (`evo_core/`)**：由配置、统一 OpenAI/DeepSeek 客户端（含 `thinking` 推理链保留与 tool-call 修复）、工作区沙箱（含 Windows Git Bash 执行与后台进程管理）、统一 `before_tool_call / after_tool_call / after_agent_finish` 执行边界、分别记录的运行/未评审交付/科学结论状态（`status / acceptance / scientific_outcome`）与 `ResearchKernel` 状态循环构成。
- **全功能插件化 (`evo_core/plugins/`)**：所有高级能力实现统一 `ResearchPlugin` 协议，可通过 YAML 或 `--disable-plugin` 一键开关：
  - `harness`（`ResearchHarnessPlugin`）：把独立实验队列、冻结源码快照、并行线程池、实验独立校验（`verify_experiment`）、失效隔离（`invalidate_experiment`）、研究笔记账本（`record_research_note`）、文献归档与用户指令应用统一接入主循环，并持续输出 `live_snapshot.json` 与外部追踪记录。
  - `literature`：内置容错的 **arXiv / OpenAlex / GitHub / Semantic Scholar / 网页 / 全文阅读 (`read_paper_fulltext`)** 工具；自动抽取 HTML/PDF 原文、标记 `fulltext_read` vs `abstract_only`、本地缓存至 `literature_db/` 并写入证据账本。
  - `sanity_gate`：写入 `.py` 后立即 AST 语法检查，并通过 `before_tool_call` **硬拦截**未过测试或含语法错误的批量/正式实验启动。
  - `budget`：支持无限制轮次 (`max_calls: null`) 或有界预算控制，主 Agent 与子 Agent 共享调用配额。
  - `compactor`：大输出自动转存文件 + 上下文窗口阈值摘要压缩（不丢失正式实验与研究记录）。
  - `subagents`：按需派发 `planner / research / code / debug / analysis / writing` 子智能体，复用统一 `before_tool_call / after_tool_call` 钩子与预算核算。
  - `memory` / `skills`：按需加载持久经验与 `SKILL.md`。
- **只读伴随问答、实时看板与运行中干预 (`evo_core/system/`)**：
  - `CompanionQAAgent`：只读读取一致快照与研究证据，回答用户进度与结果提问，不阻塞、不污染主 Agent 上下文。
  - `ResearchDashboardServer`：内置 HTTP/HTML 实时看板（`/`, `/api/progress`, `/api/events`, `/api/ask`, `/api/command`），支持查看研究进展、向问答 Agent 提问、发送 `suggestion / change_direction / pause / resume` 指令。

详见 [总体架构](docs/ARCHITECTURE.md)、[实际代码模块](docs/MODULES.md) 与 [实施路线](docs/ROADMAP.md)。

Agent 自主科研、Harness 文献/笔记/总结归档、交付包与原版 EvoScientist MCP 接入，见 [自主科研与 Harness 接入](docs/RESEARCH_WORKFLOW.md)。

正式实验的强制入口、普通命令用途、结果到决策的检查以及旧脚本接入方式，见 [实验执行与证据约束](docs/EXPERIMENT_ROUTING.md)。

## 快速运行

```powershell
# 1. API 连通性与工具调用探测
..\EvoScientist\.venv\Scripts\python.exe -m evo_core probe --config config.default.yaml

# 2. 不限轮次运行完整自主科研（可选同时开启实时 Web 看板）
..\EvoScientist\.venv\Scripts\python.exe -m evo_core run --config config.default.yaml --topic-file ..\research-harness\datasets\research_topics.jsonl --topic-id rt-005 --workspace runs/rt-005/workspace --run-dir runs/rt-005/run_meta --dashboard-port 8765

# 3. 运行中查看进度、只读问答、干预方向或单独启动看板
..\EvoScientist\.venv\Scripts\python.exe -m evo_core status runs/rt-005/run_meta
..\EvoScientist\.venv\Scripts\python.exe -m evo_core ask runs/rt-005/run_meta --question "目前在做哪个方向，有哪些已验证结果？"
..\EvoScientist\.venv\Scripts\python.exe -m evo_core steer runs/rt-005/run_meta --kind suggestion --text "补充对高维特征漂移的消融实验"
..\EvoScientist\.venv\Scripts\python.exe -m evo_core dashboard runs/rt-005/run_meta --port 8765
```
