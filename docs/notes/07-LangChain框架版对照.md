# 07 · LangChain 框架版对照：框架替我做了什么

一行总结：LangChain 是「协议适配器 + 统一数据结构 + 组合语法」，把 RAG 最小闭环压到 243 行；它省下的是胶水，不是 RAG——主线 3495 行里决定检索质量与可信度的部分一行都没省，`243 vs 3495 ≈ 1:14` 是能力范围之比，不是效率之比。

## 口径

两边可比的前提：同为 Python 3.11、同一 12 份语料、同一 agicto 端点、同一 `text-embedding-3-small` / `deepseek-chat`、切片同为 size 500 / overlap 50 与同一串中文分隔符。配置默认 `top_k=4`，主线 E1–E4 评测由 `eval/run_retrieval.py --top-k 5` 覆盖（Recall@5 至少要 5 条），框架版按 4 跑且不出评测数字，这一差异不进入对照结论。

行数按 `^` 匹配计数（含注释与空行），只统计 `src/rag_core/*.py` 26 个文件共 3495 行，不含 `rag_api/`、`eval/`、tests、`config.yaml`。框架版 3 个 `.py` 共 245 行，其中业务代码 243 行（`ingest.py` 131 + `query.py` 112）。依赖：主线 16 个核心 + 3 个 api extra；框架版 4 个（`langchain`、`langchain-openai`、`langchain-text-splitters`、`numpy`）。

## 逐层对照

| 层 | `rag-qa` 自研 | 框架版 | 框架发挥了什么 |
| --- | --- | --- | --- |
| 语料加载 | `ingest/loaders.py` 146 行：PDF/Word/MD、按扩展名路由、`doc_id` 内容哈希、`markdown_title` | `rglob("*.md")` + `read_text` 约 15 行，只支持 md | 几乎为零。1.x 主包不含 loader，`DirectoryLoader` 在 community 且拖 unstructured；只给了 `Document` 容器 |
| 切片 | `ingest/splitters.py` 390 行：fixed/hierarchical 双策略、`heading_path` 注入 `embed_text`、`_merge_units` + `_overlap_tail()` 句读回退、Chunk 双字段 | `RecursiveCharacterTextSplitter` 一个构造 + 常量约 12 行，产出 162 块 | 替掉递归切分算法。但它是另一种实现而非同一实现的封装：162 vs 168/188，标题链、embed_text、双策略全无 |
| Embedding | `embeddings.py` 66 行：自研 OpenAI 兼容客户端、分批 64、双接口、注册进 registry | `OpenAIEmbeddings` 构造 6 行 | 完全替掉 HTTP 客户端：分批、重试、错误包装 |
| 向量存储 | `stores.py` 297 行：LanceDB 列存、`doc_id` 幂等判重、`_table_exists` 不吞异常、pylance scanner 只扫文本列 | `InMemoryVectorStore` + `dump/load` 2 行，内存 + JSON | 替掉存取与 cosine 检索，但降级：无判重、无列扫描、无 optimize，`numpy` 是隐藏依赖；选型依据见 [08](./08-向量库选型.md) |
| 入库编排 | `ingest/pipeline.py` 127 行：注入 4 个 Protocol、`prepare()` dry-run、判重、多文件灌入后由调用方 optimize | `build_index()` 顺序调用约 12 行，每次全量重建 | 组件都是现成对象，编排层不再需要 |
| 检索 | `retrieval/` 6 文件 545 行：向量 / jieba BM25 / hybrid / RRF / bge 重排，两路独立、每路 10 条融合后截 4 | `as_retriever(k=4)` 一行，单路向量相似度 | 给了 Retriever 抽象与 Runnable 接口。BM25、RRF、重排全缺——正是 [03](./03-e3-混合检索.md) 里 E3/E4 的增量来源 |
| 生成 | `generate/` 3 文件 445 行：强制 `[N]` 引用、原文 `[N]` 转义、标题链与来源标题注入、6000 token 预算、引用收敛、四种拒答判定、`QAResult`、stream/ask 共用判定 | 2 个字符串 + LCEL `|` 三件套约 10 行 | 替掉 prompt 拼装、LLM 调用、输出解析、组合语法。没替引用解析、拒答、预算、流式事件 |
| LLM 客户端 | `llms.py` 60 行 | `ChatOpenAI` 构造 6 行 | 替掉协议客户端 |
| 配置/装配/契约 | `config.py` 221 + `container.py` 266 + `registry.py` 85 + `protocols.py` 146 + `contracts.py` 283 + 日志等 ≈ 1068 行 | 模块级常量 + `os.environ[...]` 约 20 行 | 无。框架不提供项目级契约与装配策略 |
| 接入层 | `cli.py` 275 行（Typer）+ `rag_api/`（FastAPI SSE、证据面板） | `sys.argv` + `print` 约 15 行 | 无 |
| 评测 | `eval/`：80 条（70 可答 + 10 无解）、可追溯率口径 A、拒答率、Recall@5、误引/误拒 | 无 | 无 |

## 框架替掉的三类东西

**一，协议适配。** `OpenAIEmbeddings` / `ChatOpenAI` 把 OpenAI 兼容 `/embeddings` 与 `/chat/completions` 的 HTTP 调用、分批、重试、错误包装收成对象；主线用 66 + 60 = 126 行自研，框架版两个构造共 12 行。注意名字里的 OpenAI 指协议不指服务商，`base_url` 指向 agicto 中转。

**二，共同数据结构（最容易被忽略的一项）。** 主线要用 `LoadedDoc` / `Chunk` / `RetrievedChunk` / `VectorHit` / `QAResult` 五个自研契约（`core/contracts.py` 283 行）才把各层接起来；框架用一个 `Document(page_content + metadata)` 就让 loader、splitter、embedding、store、retriever 全部互相对接。这是框架真正的价值：给标准件一套共同语言。

**三，组合语法。** `as_retriever` → `ChatPromptTemplate` → `ChatOpenAI` → `StrOutputParser` 用 LCEL 的 `|` 串成一条 Runnable，替代主线 `generate/pipeline.py` 里 330 行手写编排。

## 框架一行都没替的（两份直接证据）

主线把「答案合不合法」变成结构化保证，而不是靠提示词祈愿：

`generate/pipeline.py` 的 `ask()` 里，`_resolve_citations` 先收敛模型编造的 `[99]`，再由 `_classify_refusal` 分出 `no_hits` / `no_citation` / `bad_format` / `refusal_phrase` 四种拒答原因，最后才组装 `QAResult`。`retrieval/hybrid.py` 则明确要求两路独立执行、每路取 10 条，RRF 融合后再截到 4 条——因为每路只取 4 条，融合会退化成「两路各出一半、交替占位」。

框架版两样都没有：答案里不会出现 `[N]`，无解问题照答，也不产出能送进评测的结构化结果。项目一设计稿 §2（在父目录，不在本仓库）那句「框架只覆盖读文件、切分、HTTP 调用这类薄封装（各自 3-30 行）」，这次逐层实测完全验证。

## 三条设计文档里没写的边界

**一，拆包让「薄封装」也不薄。** LangChain 1.x 主包不含 loader 和 splitter，得额外装 `langchain-community`（拖 unstructured）、`langchain-text-splitters`，cosine 计算还要 `numpy`。所以「读 md」这件 3 行的事，框架版最终还是自己写 `read_text`——框架在这层没帮上忙，反而多出三个依赖。

**二，默认行为夹带额外变量。** `OpenAIEmbeddings` 默认 `check_embedding_ctx_length=True`，会先用 tiktoken 编码再解码回文本，很多兼容端点不支持 token 序列输入，必须显式关掉，否则送入模型的文本与自研版不一致；`OpenAIEmbeddings.chunk_size`（每批 64 条）与 `RecursiveCharacterTextSplitter.chunk_size`（每块 500 字）同名不同义；切分器产出 162 块而非 168/188，说明它是另一种实现，不是同一实现的封装。

**三，抽象隐藏过程。** LCEL 一行 `|` 把检索、拼装、调用、解析都收进去了，跑得通但讲不清每一环。这正是项目一总览 `PROJECT.md` §5 决策 1（在父目录，不在本仓库）坚持主实现无框架的理由：作品集要能逐层讲明白，而不是只展示一条链能跑。

## 为什么这次不出评测数字

框架版 162 块，主线 E1 是 168、E2-E4 是 188；参数与分隔符完全相同，差别来自 LangChain 的递归合并、分隔符保留与 overlap 语义。切片结果不同，指标差就无法归因到「框架」这一个变量，违反项目一设计稿 §2.1（在父目录，不在本仓库）的单一变量原则。加上框架版没有引用解析与拒答判定，本来就产不出 [06](./06-评测指标定义.md) 定义的可追溯率 / 拒答率。这里的口径是只作定性对照、不做严格归因。硬凑一份评测结果文件，反而会污染 [01](./01-e1-baseline.md) 建立的那把尺子。

## 结论：面试怎么讲

`243 vs 3495 ≈ 1:14` 最容易被误读成「框架效率是 14 倍」。真实情况是能力范围之比：如果只要「读文档 → 切片 → embedding → 检索 → 生成」的最小闭环，框架确实让 243 行跑通；但要交付主线那些指标——层级切片、混合检索、引用溯源、拒答判定、评测——框架版一行都替不了，补上去之后两边代码量会迅速收敛。

所以框架省下的是胶水，不是 RAG。这句也是「为什么主实现坚持无框架」的答案：能讲清每个环节，比少写代码更值钱。

## 挂钩面试题

**Q1「为什么主实现不用 LangChain」（30 秒版）**：先给结论——框架替的是协议适配、共同数据结构和组合语法，替不了决定效果的部分。三个例子：RRF 融合与重排框架没有，引用编号解析和四种拒答判定框架没有，评测指标框架也没有。我做了同口径的框架版对照，243 行跑通最小闭环，但答案没有引用、无解问题照答，所以主线保留自研内核，框架版只作对照实验、不进主线。

**Q2「框架版代码少 14 倍，是不是说明框架更高效」**：这是能力范围之比不是效率之比。主线 3495 行里约 1068 行是配置/装配/契约、445 行是生成层、545 行是检索层，这些恰恰是框架不提供的。框架版要补齐层级切片、混合检索、引用与拒答、评测，代码量会迅速收敛到同一量级。少写的是胶水，不是 RAG。

**Q3「用 LangChain 1.x 踩过什么坑」**：四个——主包不含 loader/splitter，要额外装 community、text-splitters、numpy；`check_embedding_ctx_length` 默认会 tiktoken 往返，非官方端点必须关掉；`chunk_size` 在 embedding 与切分器里同名不同义；框架的切分器是另一种实现，产出 162 块而自研是 168/188，导致两边指标不能严格归因。最后一条也解释了为什么对照实验要先固定口径再比数字。
