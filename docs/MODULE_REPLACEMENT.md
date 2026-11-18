# 可替换模块与稳定核心

默认单 agent 配置使用文献、笔记、实验、上下文和追踪五个原生模块。研究员直接编辑工作区文件，实验模块接收冻结的输入与运行规格。更换实现只修改 `factory` 和提供者的 `options`。替换以同版本能力的输入、输出和行为契约为前提。

## 边界

```text
ResearchKernel（模型循环、工具执行、生命周期、事件）
  → application/（科研用例、审阅、测试、授权、预算预留、证据投影）
    → ModuleRegistry（身份、权限、版本、Schema、能力路由）
      → 原生提供者（SDK / 本地实现 / 远程服务适配器）
```

核心拥有科研执行规则；模块拥有具体实现和自身数据。提供者不能通过返回 `approved=true` 或自行生成测试回执取得执行授权。科研顺序仍由研究员自主决定，结束时保留 `acceptance="not_reviewed"`，没有新增最终 LLM 评审。

原生工厂只接收 `runtime.host.ModuleContext`，不能取得整个 `ResearchSystem`、`HookContext`、可变 `RunState` 或 Registry。依赖通过 `Manifest.requires` 声明并调用 `context.capabilities.call(...)`；输入输出均为有限 JSON 数据。原生模块不接收旧式运行时钩子；提示信息可以通过只返回数据的操作提供。

## 能力契约

`application/contracts.py` 定义公共记录结构和必需操作，启动时检查。`list_modules` 返回实际操作、Schema、权限和提供者身份。

| 能力 | 必需操作 | 权威数据 |
|---|---|---|
| `literature.library@1` | `search/add/library/read/annotate/get` | 文献、实际阅读内容与论文卡片 |
| `notes.store@1` | `put/get/search` | 项目笔记、文档及版本历史 |
| `code.implementation@1` | `task/implement/prepare/submit/inspect` | 编码任务、冻结代码与运行规格 |
| `experiment.execution@1` | `submit/get/list_jobs/verify/invalidate/read_artifact/control` | 执行任务、原始结果与检查记录 |
| `conversation.context@1` | `load/save` | 按会话、角色隔离的历史 |
| `observability.trace@1` | `log_span` | 该追踪后端保存的调用记录 |

搜索历史、候选入库、笔记索引、上下文压缩、追踪查询和通用后台任务接口通过操作发现按需启用。替换时应实现工作流需要的可选操作。缺失必需操作会在启动时失败，可选操作不能被静默当作成功执行。

主要公共数据结构：

- 文献、笔记和编码任务沿用工具 v1 的 `{id, kind, text, details}` 记录信封；这是一份公共契约，不要求使用 SQLite 或同名数据库字段。
- `CodeSubmission` 的 `details` 必须包含 `files`、`manifest` 和规范化 `run`，可包含 `unit_test_paths`。`manifest` 映射规范相对路径到完整 SHA-256。`inspect(submission_id, file_path)` 返回冻结内容；文本使用原始换行，二进制内容可以标记 `encoding="base64"`。
- `ExecutionAuthorization` 由核心生成，绑定提供者身份、提交 ID、代码和运行规格指纹、完整文件哈希。
- 实验返回公共 `Job`：包括研究和计划版本、请求键、冻结规格、源码清单、执行状态、指标、产物、有效性和校验记录。调用完成与实验完成分开：提交可以返回一个仍为 `queued/running` 的 Job。
- 跨边界产物使用 `ObjectRef(kind, owner, id, version)`。引用所属提供者负责解析和版本语义，不允许把另一个提供者的 ID 当作自己的记录。

跨能力调用使用具名参数；JSON Schema 的 `properties` 顺序不具有参数顺序语义。核心不读取提供者的 `.docs`、`.documents` 或数据库路径。

## 核心科研用例

`application/coding.py` 保存独立于 Coder 的审阅决定和测试记录。存储键包含提供者身份、提交 ID、完整代码与运行规格指纹；修改文件或规格后必须重新审阅。单元测试由核心在冻结目录执行，回执也由核心持久化。

`application/execution.py` 统一构建规格、校验审阅和测试、生成授权，再调用实验能力。严格模式下，直接通过能力调用提交实验也会被核心授权边界拒绝。

`application/experiments.py` 在外部提交前事务性预留实验预算。相同请求键和相同输入可重试；请求键换输入或换提供者会明确失败。提交结果不确定时保留预算预留，不能自动释放后另起一个任务。提供者必须实现请求键幂等；核心不承诺任意外部副作用恰好执行一次。

实验提供者接收：

```text
submit(study, spec, sources, request_key, expected_manifest, execution)
```

`spec` 使用公共实验规格，但不包含主机 `source_dir`。`sources` 是文件路径到内容寻址产物引用的映射，适配器通过 `context.artifacts.read(ref)` 获取字节，再上传到远程服务或物化到自身执行目录。独立结果检查同样通过源码引用传递，无需远程后端共享主机文件系统。

调度由提供者拥有，核心不要求提供 `worker()` 或线程池对象。`control(study, execution)` 接收核心的暂停、恢复、计划版本和方向状态；本地实现保留正在执行的实验，并使过时计划的排队任务失效。远程适配器也必须保持这一行为。`execution` 为运行提示，后端连接和资源映射放在提供者自己的 `options` 中。

模型用量统一经过主机模型接口，原生 SDK 使用 observer 上报；核心预算在运行边界计入这些调用。SDK 内部的即时停止仍依赖该适配器的取消和调用上报机制。

## 证据与查询

模块保存正式记录，核心研究账本保存用于证据关联、问答和看板的投影。实验产物复制后校验内容哈希；任务身份、冻结输入、来源提供者不能被投影覆盖。

`application/projections.py` 保存待处理事件和失败原因，启动和模型调用边界重放。研究记录使用确定性投影键去重，重放保留原计划版本。模块提交成功、登记投影事件、更新查询视图不属于跨数据库分布式事务；提供者幂等与任务查询用于恢复不确定提交。投影失败会产生可见事件，不能被当作模块记录未提交而重新执行科研操作。

默认路径：

```text
workspace/.research_modules/
  core/coding/             # 核心审阅、测试与冻结源文件
  core/projections.sqlite3 # 证据投影重放记录
  providers/              # 按提供者身份隔离的宿主存储
  ...                     # 第一方模块的项目数据，沿用兼容路径
run_dir/system/
  research.sqlite3        # 核心研究账本、任务投影与预算预留
  artifacts/              # 可追溯的实验与证据产物
```

## 替换方法

需要复用旧的双 agent 模式时，可配置 OpenHands：

```yaml
researcher_tools: focused
strict_roles: true
modules:
  coding:
    contract: native
    factory: evo_core.modules.native:openhands_factory
    options: {require_review: true, max_iterations: 80}
```

更换为内置的轻量文件编辑 Agent，只改：

```yaml
modules:
  coding:
    contract: native
    factory: evo_core.modules.native:coding_factory
    options: {require_review: true, max_iterations: 80}
```

它使用宿主模型接口、独立任务目录和会话，仅能读写源文件，不能执行命令或自行批准代码。完整示例为 `examples/replaceable_modules.yaml`。独立 MCP 服务默认不拥有模型；这类提供者需要嵌入方提供模型接口，或选择自行配置 SDK 的 OpenHands 实现。

第三方工厂使用同一格式，接受一个 `ModuleContext`，返回带 `Manifest` 和 `Export` 的 `Module`。槽位名称可以改变，消费者按能力发现；换到另一个槽位时必须显式禁用旧提供者，避免同一能力有两个提供者。

## 兼容与迁移

- 未显式配置原生工厂的旧 Python API 和旧工厂仍保留兼容适配路径。新模块应使用原生契约，不依赖旧上下文和反射式接口。
- 第一方原生模块沿用项目文献、笔记、编码和上下文的旧存储位置。审阅和测试现在由核心持有，旧模块中的 `approved` 标记不会自动升级为核心授权；继续提交实验前需重新审阅、测试。
- 新原生实验后端使用项目模块自己的任务存储，核心保存查询投影。已有旧版排队/运行任务应先通过旧执行配置完成或明确对账，不能把更换 `factory` 当作活动任务迁移。
- 不同提供者之间的数据、ID 和活动任务迁移需要适配器导入/导出或显式迁移；更改工厂不会自动转换任意后端数据库。本次支持启动时替换，不支持运行中热切换。
- 原生契约是软件边界；进程内 Python 模块和本地执行器仍属于可信代码，不是操作系统沙箱。

## 验证

`tests/test_replaceable_modules.py` 包含六类模块逐个替换、全部同时替换、跨重启、源码引用传递、核心审阅/测试、权限、预算预留、指令传播、上下文压缩和投影失败重放测试。替代提供者没有旧 Python 服务对象，也不使用旧模块的数据库属性。

```powershell
..\EvoScientist\.venv\Scripts\python.exe -m pytest -q --basetemp=.pytest_tmp
```

Windows 的 MCP/HTTP 集成测试需要可用的本地回环 socket。该测试目录采用短路径，避免系统长临时路径影响文件测试。
