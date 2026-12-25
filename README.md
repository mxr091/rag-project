# 岗位需求 RAG 分析助手

**v0.3.0-preview.2　同一份岗位摘要里，出现三个技术词，就等于三项都必需吗？**

这个预览版把用户问题和岗位原文分开解析。先识别要找的岗位及条件，再逐条核对每个词的原文、限定和职责，避免把不同岗位的要求拼在一起。

[下载预览版 ZIP](https://github.com/mxr091/rag-project/archive/refs/tags/v0.3.0-preview.2.zip) · [稳定版与版本对照](https://github.com/mxr091/rag-project) · [评测和失败案例](docs/CONDITION_COMPARISON_VALIDATION.md) · [运行自己的数据](#用自己的资料运行)

## 30 秒体验

[下载交互页](https://github.com/mxr091/rag-project/releases/download/v0.3.0-preview.2/TRY_RAG.html) · [版本说明与校验值](https://github.com/mxr091/rag-project/releases/tag/v0.3.0-preview.2) · [![RAG checks](https://github.com/mxr091/rag-project/actions/workflows/quality.yml/badge.svg?branch=preview%2Frag-2026-12)](https://github.com/mxr091/rag-project/actions/workflows/quality.yml)

**自己输入问题**　下载并双击 `TRY_RAG.html`。输入「RAG 加分」查看命中栏，改成「深圳 RAG 加分」看城市筛选如何影响结果。选择「查看全部」可以核对九份合成岗位。体验页只做本地 BM25 词法排序、按栏筛选和原文摘录。

**对照固定回放**

解压后双击 `OPEN_DEMO.html`，选择 **加分与必需，分开核对**。先看处理结果，再切到证据来源。无需模型、密钥或服务器。

> 找出同时要求 RAG、Python 和部署能力的岗位，比较它们的职责差异。

| 本次检索候选 | 原文里的关键线索 | 判断 |
|---|---|---|
| 直接要求示例 | RAG、Python、模型部署经验 | 条件满足 |
| 择一与加分示例 | Python/Java，模型部署为加分项 | 语言有选择，部署属于加分 |
| 部署缺证据示例 | RAG、Python API | 缺少部署依据 |

只有第一条明确满足三项。系统保留其他两条及其不足，不会凭空补出第二个满足条件的岗位来比较职责。

[合成摘要](projects/research_assistant/demo/condition_examples.json) · [带原文位置的回放](projects/research_assistant/demo/replay.json) · [三场景演示脚本](projects/research_assistant/demo/README.md#三场景演示脚本)

## 从问题到证据

```mermaid
flowchart TD
    Q["当前问题与上轮查询"] --> I{"识别任务、对象和限制"}
    I -->|统计| M["遍历合格样本，计算频次"]
    I -->|不支持的比较| X["拒绝，保留原因"]
    I -->|岗位证据或同岗比较| R["按筛选条件召回，可选重排"]
    R --> K{"可用候选与任务类型"}
    K -->|没有证据| X
    K -->|普通问答| G["摘录或模型回答，核对引用"]
    K -->|三项比较| B["逐岗绑定技能、限定词及原文位置"]
    B --> D["按状态分组，摘引职责"]
```

[意图识别](projects/research_assistant/job_intent.py) → [入口分流](projects/research_assistant/market_analysis.py) → [证据筛选](projects/research_assistant/grounded_service.py) → [原文限定](projects/research_assistant/requirement_parser.py) → [同岗分组](projects/research_assistant/condition_comparison.py)

### 如何验证

- 在项目目录运行 `python -m unittest test_job_intent test_requirement_parser`，分别看问法和原文限定的回归。完整安装与测试见[测试与净室验证](#测试与净室验证)。
- 上一轮同题盲测中，意图路由与默认入口有提升，证据判定两版均为 **8/10**。本预览版修复两处已知漏判，尚未另做新题验收。完整结果与限制见[评测说明](docs/CONDITION_COMPARISON_VALIDATION.md)。
- 五个回放案例均为固定材料。条件核对使用合成摘要和本地规则，普通岗位回放使用关键词检索与摘录，PDF 来自一次历史模型记录。仅对本次候选负责，无法确认岗位仍在招聘。[结构化抽取实验](projects/research_assistant/STRUCTURED_EXTRACTION.md)默认关闭。

## 项目亮点

| 能力 | 实现 | 证据边界 |
|---|---|---|
| 多路检索 | BM25 词法、BGE 向量、RRF 混合 | BM25 仅是词法基线；公开包不附完整研究索引 |
| 二阶段排序 | Cross-Encoder ReRank | 只对候选池重排，不能找回首阶段漏掉的文档 |
| Grounded 回答 | 引用编号、来源回查、无证据拒答 | 引用格式正确不等于结论天然正确 |
| 条件核对 | 本地核对 RAG/Python/部署，保留限定、原文位置与职责摘引 | 有限句式与完整摘要；合成反例不代表真实岗位准确率 |
| 本地网页 | FastAPI + 原生 HTML，懒加载 RAG 服务 | 需要使用者自己的数据、索引和模型配置 |
| 受控真实验收 | 最多三个付费 RAG 场景，另有本地条件核对与统计，零自动重试 | 必须显式确认付费参数；不作为生产稳定性证明 |
| 可复现评测 | Recall@K、MRR、nDCG、引用/拒答回归 | 固定回归集结果不能外推为开放世界准确率 |
| 持久化后端 | SQLAlchemy、迁移、幂等重放、乐观锁复查 | 演示使用 SQLite；不能冒充 PostgreSQL 生产验证 |
| PDF 证据问答 | 页码、坐标、范围检索、原文数值检查 | 不含扫描 OCR、通用图形理解或跨页表格合并 |

## 代码位置

主要源码位于 `projects/research_assistant/`：

| 入口 | 用途 |
|---|---|
| `personal_live_web.py` | 启动本版本的本地网页链路 |
| `personal_live_cli.py` | 在终端中连续提问，复用已加载模型 |
| `run_live_web_scenarios.py` | 显式付费确认后的受控真实场景验收 |
| `cli.py` | 词法、向量、混合和重排策略的通用命令行 |
| `service_factory.py` | 装配检索、重排、生成和市场统计服务 |
| `grounded_service.py` | Grounded 生成、引用合同、拒答和截断处理 |
| `condition_comparison.py` | 三条件有限语法、来源绑定、分组与职责摘引 |
| `job_intent.py` | 追问、任务、条件与限制识别 |
| `requirement_parser.py` | 证据词项、限定、主体作用域和清单回指 |
| `condition_evaluation.py` | 冻结挑战集评测，分别报告精确符合、弃权与误升级 |
| `rag_evaluation.py` | 回答、引用与拒答评测 |
| `backend_api.py`、`job_backend/` | 版本快照、保存评估、幂等与复查冲突 |
| `pdf_cli.py`、`pdf_api.py`、`pdf_module/` | 原生 PDF 证据问答扩展 |

本包只保留公开交付所需的原创代码、少量来源摘录和测试。完整岗位库、第三方 PDF、向量索引、模型缓存、日志、数据库、个人资料和密钥均未包含。

## 用自己的资料运行

只看离线演示可以跳过这一节。以下示例使用 Python 3.12。在解压后的项目目录操作，命令块以 Bash 或逐行执行为例。Windows PowerShell 可使用 `.venv\Scripts\python.exe` 代替 `python`，多行 Bash 命令可合并为一行。

### 1. 创建环境

```bash
cd projects/research_assistant
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements-live.txt
```

`requirements-live.txt` 包含网页、后端、Embedding 和 ReRank 依赖。只跑下面的词法摘录命令时，可以改装 `requirements-api.txt`。首次使用 BGE 或重排模型时，可能需要下载模型文件。

### 2. 准备自己的岗位数据

请只使用自己有权处理的资料。岗位问答可用 `id,job_title,company,city,duties_summary,source_url` 起步。三条件核对需要完整的单岗位摘要。在每条比较候选中填写 `job_title`、`skills_summary`、`duties_summary`、`requirements_summary` 和 `normalized_skills`，并让这些字段保留在同一个 Chunk 内。`normalized_skills` 用于保留摘要结构与独立标签，条件判断依据技能、职责和任职原文。

```python
from document import load_job_csv_documents, chunk_document, write_chunks_jsonl

docs = load_job_csv_documents("data/local/jobs.csv")
chunks = [chunk for document in docs for chunk in chunk_document(document)]
write_chunks_jsonl(chunks, "data/processed/jobs_enriched_chunks.jsonl")
```

普通 `.md` / `.txt` 可以使用 `load_text_documents`。词法摘录仅需上一步生成的 Chunk 文件，可以先验证数据和引用。

```bash
python cli.py "你的问题" --strategy lexical --generator extractive --chunks-path data/processed/jobs_enriched_chunks.jsonl
```

准备运行下面的真实网页时，使用 `requirements-live.txt`，并建立网页所需的向量索引。

```bash
python job_vector_cli.py --index-path data/index/jobs_enriched_vectors.json build --chunks-path data/processed/jobs_enriched_chunks.jsonl
```

### 3. 配置自己的模型

复制 `projects/research_assistant/.env.example` 为同目录下的 `.env`，再填写 OpenAI-compatible Chat Completions 服务的 Key、完整 HTTPS endpoint 和模型名。也可以在当前进程中设置同名环境变量。

```dotenv
MODEL_API_KEY=
MODEL_ENDPOINT=https://your-provider.example/v1/chat/completions
MODEL_NAME=your-model-name
```

真实 Key 不应提交到 Git。项目的 `.gitignore` 会忽略 `.env`、日志、数据、索引和输出目录。

### 4. 启动网页

Windows 可以从仓库根目录运行 `START_LIVE_RAG_WEB.cmd`。其他平台或终端用户可以在项目目录运行：

```bash
python personal_live_web.py
```

默认网页地址为 `http://127.0.0.1:8000/`。服务只绑定本机回环地址；首次真正提问才加载检索模型。普通问答使用外部生成模型；支持的三条件比较使用本地核对，`answer_mode=condition_comparison`、`model_usage=null`。个人入口的通用生成固定零自动重试、单次最多 1500 完成 tokens（包含推理），输入没有总 token 硬上限。

例如：“哪些岗位同时要求Python、RAG和模型部署经验？请比较工作职责，缺乏依据的不要补充。”核对仅面向本次检索候选；语言择一、加分与未知不能当作三项满足。要求、职责和标准化标签应分别保存，不能从 API 或 Docker 推断部署。附加年限等未支持条件明确拒绝。支持范围、固定评测及未验证边界见[条件核对验收](docs/CONDITION_COMPARISON_VALIDATION.md)。

仅检查配置而不加载模型、不启动服务、不调用 API：

```bash
python personal_live_web.py --check-config
```

## 受控真实场景验收

先启动网页服务，再在另一个终端运行：

```bash
python run_live_web_scenarios.py \
  --execute-real-api \
  --base-url http://127.0.0.1:8000
```

没有 `--execute-real-api` 时，运行器会直接拒绝执行。完整套件最多发起三个付费 RAG 请求，自动重试为 0，另有不调用模型的条件核对与确定性市场统计。报告写入被 Git 忽略的 `output/`。

2026-09-26 的一次真实环境验收中，三个 RAG 场景生成了完整带引答案，一个复杂 Top-5 比较因输出达到上限而安全失败；确定性市场统计没有模型 usage。完整过程、费用口径和未验证边界见 [真实场景验收记录](docs/LIVE_WEB_VALIDATION_2026-09-26.md)。这不是开放世界准确率、并发、生产 SLO 或长期费用证明。

## 测试与净室验证

[持续集成](.github/workflows/quality.yml)在推送和拉取请求时执行公开测试、导出校验与解压验证。安装 Python 3.12 与 Node.js 22 后，可在仓库根目录执行 `python tools/check_lite_demo.py` 对照前端与 Python 的排序、分数和筛选行为。直接打开体验页无需安装这些工具。

在项目目录运行公开包单元测试。净室校验还会导入工作流与 PDF 入口，先安装对应的依赖。

```bash
python -m pip install -r requirements-backend.txt -r requirements-workflow.txt -r requirements-pdf-test.txt
```

```bash
python -m unittest \
  test_demo_replay \
  test_personal_live_cli \
  test_personal_live_web \
  test_live_web_scenarios \
  test_condition_comparison \
  test_condition_evaluation \
  test_requirement_parser \
  test_job_intent \
  test_grounded_service \
  test_structured_extraction
```

将重新生成的离线演示放入新目录，便于和随包版本对照。

```bash
python demo_replay.py --output output/rebuilt-demo --runtime output/rebuilt-runtime
```

从仓库根目录可以重新导出一个只含白名单文件的目录与 ZIP，并在独立临时目录中验证清单哈希、Python 语法、README 链接、测试、条件演示重建、再次导出、导入、自备 CSV 路径和词法 CLI：

```bash
python tools/export_replay_project.py output/public-release
python tools/validate_replay_export.py output/public-release.zip
```

净室验证不会安装新依赖、不会打开浏览器、不会调用真实模型。发布前仍应在目标机器上按依赖文件重新安装并验证。

## PDF 扩展

```bash
python -m pip install -r requirements-pdf.txt
python pdf_cli.py ingest path/to/your.pdf
python pdf_cli.py list
python pdf_cli.py ask --document 返回的文档ID --question "你的问题"
```

默认使用原文摘录，不调用模型。需要模型回答时显式使用 `--mode model`。非空输出不能当作 PDF 全文解析正确的证明。

## 后端扩展

岗位后端需要 `DATABASE_URL` 与至少 32 个 ASCII 字符的 `BACKEND_API_TOKEN`：

```bash
python backend_cli.py migrate
uvicorn backend_api:create_app --factory --host 127.0.0.1 --port 8011
```

它与只读 `/ask`、PDF API 是独立入口，尚未整合为一个公网多用户平台。

## 许可与第三方资料

本公开包中的原创代码按 [MIT License](LICENSE) 提供。第三方依赖继续适用各自许可。演示中的两条招聘摘要和厂商说明节选只用于展示证据链，权利归各来源权利人；MIT 许可不构成对第三方材料的再许可。
