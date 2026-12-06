---
name: rag-kb-eval
description: 在 rag-qa 项目内重建索引并跑单变量检索评测。用于换语料、改切片策略、改检索模式后验证效果，产出 Recall@k、HitRate@k、可追溯率、误引率的对比。当用户提到重建索引、跑评测、换语料、对比检索策略、验证 RAG 效果时使用。
---

# 知识库构建与对照评测

## 何时用

- 换了语料（政策文档 → 技术文档 / 故障案例）
- 改了切片策略（fixed ↔ hierarchical）
- 改了检索模式（vector ↔ hybrid）或重排开关
- 要回答“这次改动到底有没有变好”

## 前置检查

```bash
uv sync                        # 依赖装齐
grep API_KEY .env              # embedding 与 rerank 都要密钥
ls data/                       # 语料目录存在
uv run python eval/check_gold.py   # 标注自检，0 处不中才往下跑
```

换语料时自检要连同口径一起换，否则会用旧语料的口径判新语料：

```bash
uv run python eval/check_gold.py \
    --questions data/eval/questions-tech.jsonl --docs data/corpus-tech \
    --types tech --expect single=20,cross=0,unanswerable=5
```

## 标准流程

### 1. 建索引

```bash
uv run rag-qa ingest --dry-run --sample 5   # 先只看切分，不写库
uv run rag-qa ingest                        # 正式建索引（sha256 判重，幂等）
```

`--dry-run` 必做。先确认块边界落在句号上、标题链注入正确，再入库。
跳过这步直接 ingest，切错了要推倒重建一次，白烧一遍 embedding。

### 2. 跑评测

```bash
uv run python eval/run_retrieval.py --mode vector -k 5
uv run python eval/run_retrieval.py --mode hybrid -k 5
```

`--mode` 覆盖配置里的 `retrieval.mode`，**不需要重建索引**。

### 3. 单变量对照

一次只改一个，否则指标差异无法归因。

| 组 | chunking | retrieval | rerank | 需重建索引 |
|---|---|---|---|---|
| E1 | fixed | vector | off | 是 |
| E2 | hierarchical | vector | off | 是 |
| E3 | hierarchical | hybrid | off | 否 |
| E4 | hierarchical | hybrid | on | 否 |

## 硬性约束（都是踩过的）

**1. 换切片策略必须先删索引。**
ingest 按 sha256 判重，不删就全部 skipped，库里仍是旧策略切出的块——
会得到一份“配置写着 fixed、实际是 hierarchical”的假索引。

```bash
docker compose down          # 先停服务，免得它拿着已删目录报错
rm -rf data/index
# 这时再改 config.yaml 的 chunking.strategy
uv run rag-qa ingest
```

顺序本身不影响结果，影响的是漏一步时的后果：
先改再删、漏了删 → 假数据，污染结论；先删再改、漏了改 → 只是白跑几分钟，数据不假。

**2. rerank 单次请求上限 10。**
服务端 11 个起只返回 10 个，**且不报错**，超出的候选被静默挤出竞争。
`batch_size` 必须 ≤ 10，否则 Top-k 指标建立在一个残缺的候选池上。

**3. 距离度量必须显式写 cosine。**
LanceDB 不指定时默认走 L2，语义排序口径会不一致。改度量等于重建索引，只能在建表前定。

**4. 评测集不能自己出、自己答。**
出题人 = 建系统的人，指标天然偏高。要留 held-out 文档，
从出题到调参全程不参与，只用它测。

## 输出物

- `eval/results/*.json`：逐题命中明细
- 对照表：Recall@k / HitRate@k / 可追溯率 / 误引率 / p50 时延
- 结论只写“某个变量带来了多少增量”，不写“系统准确率 99%”

## 换语料检查清单

- [ ] 新语料有标题结构吗？没有就退回 fixed，别硬上 hierarchical
- [ ] 术语是否稳定？BM25 这一路依赖词面一致，术语漂移会掉分
- [ ] 拒答阈值要不要重定？原阈值是在旧语料上调出来的
- [ ] 评测集重出多少条？至少 20 条可答 + 5 条无解
- [ ] 标注自检换口径重跑了吗（`--types` / `--expect` 跟着语料换）
- [ ] 旧索引删了吗（见约束 1）
- [ ] 重排 batch_size 还是 10 吗
