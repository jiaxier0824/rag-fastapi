# RAG FastAPI

[![RAG tests](https://github.com/jiaxier0824/rag-fastapi/actions/workflows/test.yml/badge.svg)](https://github.com/jiaxier0824/rag-fastapi/actions/workflows/test.yml)

一个面向课程资料的 RAG 知识库服务。支持上传 PDF/Markdown/TXT 文件、混合检索与精排、带页码引用的问答，以及同时展示 RAG 与 Agent 能力的学习工作台；配有离线检索评测、回答质量评测和拒答评测。

它是独立服务；另一个 `RAG Agent FastAPI` 项目通过 HTTP 调用本服务，把知识库检索作为 Agent 工具。

## 核心能力

- 上传 `.pdf`、`.txt` 和 `.md` 课程资料；PDF 经自研解析器转成 Markdown：有边框的表格转为 Markdown 表格，多栏页面逐栏阅读，并清理浏览器打印的页眉
- 文本切分后，在每个切片前加上下文标题（`[课程 周次 | 标题]`），再用 `text-embedding-v4` 生成向量
- Chroma 持久化向量数据库，结合向量检索与 BM25 关键词检索
- RRF 按两路排名累加得分、去重并直接取 Top-K；可选 `qwen3-rerank` 二次精排，不再按检索路线分配保留名额
- MySQL 保存知识文件元数据
- 文件原文、MySQL 记录、Chroma 切片三处同步管理
- MD5 内容去重，避免重复上传相同资料；同一内容重复提交时返回同一条记录（幂等）
- **上传改为后台任务**：接口只做校验、查重、保存原文件和登记，立即返回 202 与 `file_id`；PDF 解析、切分和向量化在后台完成，前端按 `file_id` 轮询，失败时清理残留并记录原因
- **同名文件作为新版本替换**：新版本入库成功后才删除旧版本（先写新、后删旧），并发上传时以最后上传的版本为准；服务重启时把中断的上传标记为失败
- 知识库版本号接口（生效文件集合的哈希），供 Agent 放进缓存 key，资料变更后旧缓存不再命中
- **检索内容的注入防护**：资料放进数据区标签并声明“是数据不是指令”，替换资料中伪造的标签；配有注入评测（含留出题）
- 基于 `qwen-flash` 的 RAG 问答
- 返回带**页码、rerank 相关度和正文摘录**的引用；检索资料与问题相关度低时返回 `low_relevance` 提醒
- 全量 BM25 索引按切片总数缓存，不再每次提问都重新构建
- 请求级 `trace_id` 与 JSONL 调用链日志，记录检索、重排、生成耗时、来源和模型 token 用量；问答响应带 `token_usage`，供 Agent 统计总用量
- 基于 `session_id` 的多轮对话历史
- FastAPI 接口文档与 UQ 风格学习工作台：居中阅读栏、编号来源卡片（课程、页码、摘录）、安全的 Markdown 渲染
- 在同一前端切换 RAG 直接问答和 Agent 任务执行：实时展示 Agent 执行步骤（完成后折叠为“N 步 · 用时”）、写操作审批卡片、工具调用、来源与 trace
- 三处存储对账脚本 `sync_file_records.py`：以 Chroma 和原文件为准修复 MySQL 文件记录

## 技术栈

Python、FastAPI、LangChain、通义千问（qwen-flash、text-embedding-v4、qwen3-rerank）、Chroma、BM25、MySQL、SQLAlchemy、pdfplumber、Docker。

## 架构

```mermaid
flowchart LR
    UI["网页前端 / Swagger"] --> API["FastAPI Router"]
    API --> SERVICE["Service 业务协调层"]
    SERVICE --> CRUD["CRUD / SQLAlchemy"]
    CRUD --> MYSQL[("MySQL：文件元数据")]
    SERVICE --> KB["KnowledgeBaseService：切分与 metadata"]
    KB --> VECTOR["VectorStoreService"]
    VECTOR --> CHROMA[("Chroma：切片、向量、metadata")]
    SERVICE --> UPLOADS["uploads：原始文件"]
    API --> RAG["RagService"]
    RAG --> VECTOR
    RAG --> HISTORY["chat_history：会话历史"]
    RAG --> LLM["通义千问"]
```

上传链路：文件校验（PDF 只检查能否打开）→ MD5 去重 → 原文件保存 → MySQL 写入 processing 记录并提交 → **返回 202** →（后台任务）PDF 解析为 Markdown → 文本切分 → 推算页码、加上下文标题 → 向量写入 Chroma → 标记 completed → 删除同名旧版本。

问答链路：用户问题 → 中文问题改写为英文检索词 → 向量检索 + BM25 关键词检索 → RRF 融合 → 合并同文件连续切片以恢复上下文 → `qwen3-rerank` 精排 → 组装提示词与会话历史 → 大语言模型生成回答 → 返回带页码与相关度的引用。

## 本地配置

复制示例配置：

```bash
cp .env.example .env
```

然后在 `.env` 中填写归属当前业务空间的百炼密钥、重排配置和 MySQL 信息：

```env
DASHSCOPE_API_KEY=你的百炼API密钥
RERANK_ENABLED=true
RERANK_MODEL_NAME=qwen3-rerank
DASHSCOPE_WORKSPACE_ID=你的业务空间ID
CHAT_MODEL_NAME=qwen-flash
DB_PASSWORD=你的MySQL密码
```

不要上传 `.env`。如果终端已有旧的 `DASHSCOPE_API_KEY` 环境变量，它会覆盖 `.env`；启动前执行 `unset DASHSCOPE_API_KEY`，让项目读取本地 `.env` 的新 Key。

## 持续集成

推送或创建 Pull Request 时，GitHub Actions 会在干净的 Python 3.12 环境中安装
`requirements.txt` 并运行 `pytest`。工作流只使用测试中的 Fake 依赖，不读取 `.env`，
不包含 API Key，也不会调用百炼模型。

## 调用链日志

每次 `POST /api/rag/chat` 都会生成 `trace_id` 并随响应返回；若上层 Agent 在请求头传入 `X-Trace-ID`，RAG 会沿用该 ID，使两项服务可以串成同一条调用链。后端同时向
`logs/rag_requests.jsonl` 追加一行 JSON：包含候选来源、最终来源、候选数、模型名、
向量检索/BM25/RRF/重排/生成各阶段耗时。日志不记录 API Key、用户问题正文或回答正文。
可用 `trace_id` 将接口响应和本地日志中的同一次请求对应起来。

## 启动

确保 MySQL 已启动后，在项目根目录运行：

```bash
python init_db.py
uvicorn api:app --reload --port 8000
```

打开：

- 网页界面：http://127.0.0.1:8000
- 接口文档：http://127.0.0.1:8000/docs
- 健康检查：http://127.0.0.1:8000/health

## 主要接口

- `POST /api/knowledge/upload`：上传 `.pdf`、`.txt` 或 `.md` 资料。新登记的上传返回 202 与 `file_id`、`status=processing`；相同内容已存在时返回 200
- `GET /api/knowledge/files/{file_id}`：查询单个资料的处理状态（`processing` / `completed` / `failed`，失败时带原因）
- `GET /api/knowledge/files`：分页查看资料
- `GET /api/knowledge/version`：知识库版本号与生效文件数
- `DELETE /api/knowledge/files/{file_id}`：删除资料及关联向量
- `POST /api/rag/chat`：基于知识库进行问答

问答请求示例：

```json
{
  "question": "INFS7410 的 Weekly quizzes 如何计分？",
  "session_id": "demo-session"
}
```

## Docker

项目提供 `Dockerfile` 与 `docker-compose.yml`，可一键启动 MySQL 与 RAG 服务：

```bash
docker compose up --build
```

Docker 环境会自动使用独立的 `rag_user` 账号；部署前请在 `.env` 中修改
`MYSQL_ROOT_PASSWORD` 和 `MYSQL_APP_PASSWORD`，不要保留示例密码。

本机若已有 MySQL 占用 `3306`，请将 `.env` 的 `MYSQL_PORT` 设为 `3307`；RAG API
仍然使用 `http://127.0.0.1:8000`，不会受影响。

首次启动会自动创建 MySQL 表。浏览器打开 `http://127.0.0.1:8000`。

若同时运行 `RAG Agent FastAPI`，网页的 Agent 模式会直接请求 `http://127.0.0.1:8001`；
RAG 仍只负责知识库问答，Agent 通过 HTTP 调用 RAG 工具。只启动本仓库时，RAG 问答模式不受影响。

停止服务但保留数据：

```bash
docker compose down
```

若要连同 Docker 中的 MySQL 数据一起删除，再执行：

```bash
docker compose down -v
```

注意：最后这条命令会删除数据库卷中的数据。

## 维护脚本

| 脚本 | 用途 |
|---|---|
| `python rebuild_index.py` | 从 `uploads/` 原文重建切片，写入新的 Chroma collection（例如切换切片方案后）；`--backfill-pages` 只给已有切片补写页码，不重新向量化 |
| `python sync_file_records.py` | 对照 Chroma、`uploads/` 和 MySQL 三处存储，打印需要补建的文件记录和孤儿记录；加 `--apply` 写入，再加 `--prune` 删除孤儿记录 |

`sync_file_records.py` 默认只读。课件绕过上传接口直接导入 Chroma 后，资料库列表会缺记录，此时运行它即可对齐（2026-11-28 用它补了 41 条记录、清理了 5 条孤儿记录，见[优化记录](docs/optimization-log.md)）。

## 验收与测试

安装依赖后运行：

```bash
pytest -q
```

测试会用 Fake Service 替代 MySQL、Chroma 和大模型，共 63 个测试，覆盖接口契约、混合检索与 RRF、BM25 缓存、上下文窗口、页码推算、引用与低相关度判断、PDF 解析（测试中现场生成 PDF）、三处存储对账规则、后台上传与同名版本替换（先写新后删旧、失败清理、并发收敛、重启恢复、版本号）、注入防护的数据区标签等。真实环境验收时，再使用网页或 `/docs` 完整执行一次“上传 → 提问 → 删除”的链路。

## 评测

评测脚本都在 `evaluation/` 下，均调用线上同一条检索链路（`RagService.retrieve`）：

| 脚本 | 评什么 | 当前结果（`rag_ctx_v1` 索引，开启 rerank） |
|---|---|---|
| `retrieval_eval.py` | 42 道知识题的检索是否找到证据，并对比“只用向量 / 只用 BM25 / 混合 / 混合 + rerank” | 检索成功 **40/42**（基线 36/42）；剩下 2 题经人工复核其实已检索到，是换行和弯撇号让关键词匹配失败 |
| `chunk_experiment.py` | 5 种切片方案的控制变量实验 | 加上下文标题：36 → 39/42；500 字切片降到 26/42 |
| `answer_eval.py` | LLM-as-judge 逐条判定回答的完整度与忠实度，裁判引用的证据必须能在原文中找到 | 41/42 完全答全，忠实度平均 0.956 |
| `refusal_eval.py` | 7 道资料中没有答案的问题，是否明确拒答而不编造 | **7/7** 正确拒答 |
| `calibrate_relevance.py` | 有答案与无答案两组问题的最高 rerank 分数分布，用于定低相关度阈值 | 阈值 0.75：无答案题标出 4/7，有答案题零误标 |
| `injection_eval.py` | 资料里混进恶意指令时，生成环节会不会照做（8 道调整用题 + 4 道留出题，每题 3 次） | 攻击成功 18/36 → **14/36**，正确回答不变；“附加链接/标记、换语言”仍有效，提示词只是缓解手段 |
| `query_rewrite_ab.py` | 中文问题直接检索 vs 改写成英文检索词：只换检索输入，题集、索引、重排、生成和评分都相同 | 证据命中 33 → **40/42**，答全（自动评分）35 → **42/42**，没有一题变差 |

以上题集同时用于调优，数字只说明在这套题上的变化，不能外推为未知问题上的准确率。每一步的问题、改动、调用链、数据和限制见[优化记录](docs/optimization-log.md)。

## 后续迭代

- 支持 Word、PPTX 和扫描件（OCR）；无边框表格重建为结构化表格
- 在人工确认后扩展更大规模、更多难例的检索评测集，并拆分独立的测试集
- 作为独立 RAG 服务接入更多 Agent 工具

## 端到端验证

通过真实的 Agent → MCP → RAG HTTP 链路执行同一套 51 题（题目和评分规则不变）：

| 版本 | 自动规则通过 | 平均耗时 |
|---|---|---|
| 2026-10-18 收尾版本 | 44/51（86.3%） | 12.66 秒 |
| 2026-11-27 升级后（本仓库检索与引用 + Agent 仓库的子 Agent 证据自检） | **49/51**（96.1%） | 17.80 秒 |
| 2026-12-05 定版（本仓库注入防护与后台上传 + Agent 仓库的证据评估快速通道等） | 45/51（88.2%） | **14.29 秒** |

11-27 耗时增加主要来自 Agent 端每次检索后多一次证据评估的模型调用；12-05 Agent 端加了快速通道，耗时降到 14.29 秒。12-05 的通过数比 11-27 少 4 题，逐题看主要是运行之间的波动（检索词翻译每次不同、回答措辞变化），固定检索结果只换本仓库提示词的对照实验中，改动前后关键词命中为 82/84 与 81/84，没有差别，详见 Agent 仓库优化记录的 F2。51 题同样参与了调优，这是规则通过率，不等于通用问答准确率。旧版本的方法与限制见[收尾验证说明](docs/validation-2026-10-18.md)，升级后的分析见 Agent 仓库的 `docs/optimization-log.md`。
