# RAG 优化记录（2026-11 起）

在 `feat/retrieval-evaluation` 分支上逐步升级。每一步都按同一个顺序记录：**问题 → 改动 → 调用链 → 验证数据 → 面试讲法 → 限制**。

所有数字都基于 `evaluation/retrieval_cases.json` 中的 42 道课程知识题。这套题同时用来选择方案，所以数字只说明**在这套题上**的变化，不能外推为未知问题上的准确率。

---

## 第 1 步：建立离线检索评测（commit `c85dd49`）

### 要解决的问题

原有的端到端评测（44/51）把检索和生成混在一起，答错一题时分不清是没检索到，还是检索到了但没答好。也无法回答“BM25 和 rerank 是否真的有用”。

### 改动

- `rag.py:129` 新增 `RagService.retrieve()`：把原来写在 `ask()` 里的检索步骤（改写 → 混合召回 → 相邻上下文恢复 → 重排）抽成独立方法，返回 `RetrievalResult`（`rag.py:39`）。
- `rag.py:182`：`ask()` 改为调用 `self.retrieve(question)`。**线上问答和离线评测走的是同一条代码路径**。
- `evaluation/retrieval_eval.py`：只跑检索、不调用生成模型，通过关闭某一路召回或重排做消融（`apply_config`，第 89 行）。

### 一次评测的调用链

1. `main()` 读取 42 道题，把中文问题翻译后的英文检索词缓存到 `query_cache.json`。各配置共用同一个检索词，避免模型改写的随机波动影响对比。
2. `apply_config()` 按配置替换方法。例如 BM25-only 时，把向量检索替换为返回空列表的函数。
3. `evaluate_case()`（第 103 行）调用 `rag_service.retrieve(question, retrieval_query=缓存词)`，向下进入线上链路：
   - `rag.py:148` → `vector_store.search_with_trace()`：向量和 BM25 两路召回，再经 RRF 融合
   - `rag.py:153` → `expand_context_windows()`：合并同一文件里相邻的命中切片
   - `rag.py:156` → `rerank_service.rerank()`：重排后取前 3
4. `retrieve()` 返回 `RetrievalResult` 后，`evaluate_case()` 计算下面的指标：

| 指标 | 含义 |
|---|---|
| source_hit | 最终 3 段里是否有期望来源文件 |
| source_MRR | 期望来源第一次出现的排名倒数 |
| candidate_source_hit | 重排前的候选里是否有期望来源（用于判断问题出在召回还是重排） |
| keyword_recall | 期望关键词在最终上下文原文中的覆盖比例 |
| **evidence_hit** | 所有关键词都被覆盖，即“检索成功” |

### 基线数据（旧索引 `rag`）

| 配置 | evidence_hit |
|---|---|
| 只用向量 | 33/42 |
| 只用 BM25 | 32/42 |
| 混合检索（RRF） | **36/42** |
| 混合检索 + rerank | 36/42（修好 2 题、弄坏 2 题，检索耗时多约 1.8 秒） |

**失败原因分析**：6 道失败题中，4 道是**文件找对了，但没找到包含答案的段落**；1 道是召回错了文件；另有 2 道的期望关键词在课件原文里不存在（中文意译），无论检索效果如何都匹配不上，属于评分方法的限制（其中 1 题与召回失败的那道重叠）。

---

## 第 2 步：切片上下文标题（commit `5fbd205`）

### 要解决的问题

基线的主要失败是“文件对了、段落不对”。一个切片单独存放时，正文里往往不包含“属于哪门课、哪一周”，例如只有 “Weight 40%, Due date …”。这些信息只存在 metadata 里，而 metadata 不参与向量化，也不参与 BM25。

### 改动

- `knowledge_base.py:13` `build_chunk_header()`：由文件名生成标题，例如
  `DECO6500_Week07_What_The_Evidence_Can_Tell_You.md` → `[DECO6500 Week07 | What The Evidence Can Tell You]`
- `knowledge_base.py:71-73`：**先切分，再把标题加到每个切片开头**。切片边界和数量都不变，MySQL 中的 `chunk_count` 依然准确。
- `config/settings.py:32`：新增开关 `chunk_context_header`，默认开启。
- `config/settings.py:22`：默认 collection 改为 `rag_ctx_v1`。旧的 `rag` 保留，需要回退时在 `.env` 里设置 `CHROMA_COLLECTION_NAME=rag` 即可。
- `rebuild_index.py`：从 `uploads/` 原文经正式入库代码重建索引。它有两道保护：目标和来源不能是同一个 collection；目标已有数据时拒绝写入。

### 入库调用链（上传一个新文件时）

`routers/knowledge.py` 上传接口 → `services/knowledge_file.py:116` 调用 `KnowledgeBaseService.add_texts(data, filename, file_id)` → `split_text()` 得到原始切片列表 → 用 `build_chunk_header(filename)` 生成标题字符串 → 列表推导式为每个切片加上 `"{标题}\n{切片}"` → 为每个切片附上 metadata（source、file_id、chunk_index）→ `VectorStoreService.add_texts()` → Chroma 调用 embedding 把**带标题的文本**转成向量并持久化 → 返回 document_id 列表，其长度就是 chunk_count。

### 实验设计（控制变量）

`evaluation/chunk_experiment.py` 把同样的 41 个文件按 5 种方案分别建成独立的实验索引（`evaluation/chroma_exp/`，不碰线上数据），然后用同一套题评测（混合检索，top 3）：

| 方案 | 切片大小 | 加标题 | evidence_hit | 平均上下文字数 |
|---|---|---|---|---|
| plain_1000（对照组，和线上相同） | 1000 | 否 | 36/42 | 3998 |
| **ctx_1000** | 1000 | 是 | **39/42** | 4104 |
| ctx_800 | 800 | 是 | 37/42 | 3051 |
| ctx_500 | 500 | 是 | 30/42 | 2016 |
| plain_500 | 500 | 否 | 26/42 | 1921 |

- 对照组的结果与线上基线完全一致（36/42），说明实验方法可靠。
- ctx_1000 修好了 3 题（数据挖掘定义、假设可证伪、分歧不取平均），**没有弄坏任何一题**。
- 切小反而变差：500 字时来源命中达到 100%，但 top 3 的上下文只有约一半字数，答案被切散、凑不齐。

### 正式索引 `rag_ctx_v1` 上的复测

| 配置 | 旧索引 | 新索引 |
|---|---|---|
| 只用向量 | 33 | 34 |
| 只用 BM25 | 32 | 34 |
| 混合检索 | 36 | **39** |
| 混合检索 + rerank | 36 | **40** |

在新索引上，rerank 修好了 1 题（学术写作中的作者声音），没有弄坏任何一题，所以**保留开启**。剩下的 2 道失败题，就是关键词在原文中不存在的那 2 道。

**推测（未单独验证）**：标题让 rerank 模型也看到了切片属于哪门课、哪一周，所以它在新索引上判断得更准。

### 面试讲法

> 我先建立了检索评测，把检索和生成分开评估，发现主要的失败原因是“文件找对了，但段落没找准”：切片单独存放时，丢失了所属课程和周次的信息。于是我用控制变量的方法对比了 5 种切片方案。给切片加上上下文标题后，混合检索的成功率从 36/42 提升到 39/42，没有引入新的失败；加上 rerank 后达到 40/42。剩下的 2 题是评分关键词在原文中不存在，属于评测方法的边界。另外，直觉上“切小更准”在实验中被证伪：固定取前 3 段时，500 字的切片让成功率降到了 26/42。

### 限制

- 关键词按子串匹配，像 "13" 这样的短数字可能误命中，中文意译也匹配不上英文原文。
- 方案是用这 42 题选出来的；加标题属于通用做法，不是针对某道题写的规则，但仍然缺少一套独立的测试集来验证。
- 表中各配置的检索耗时不能直接比较：问题向量做了缓存，只有第一组配置付出了 embedding 请求的耗时。rerank 的额外耗时约为 1.8 秒。
