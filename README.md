# Memoriae（白泽）

面向 Hermes Agent 的长期记忆插件：PostgreSQL + pgvector 语义知识库。

对话每轮自动入队；后台批量抽取事实、整理归并、归纳认识；每轮对话前检索相关记忆注入上下文——跨会话不失忆，数据全在本地。

## 工作原理

```
sync_turn（每轮对话后）
  └─ 对话入队（memoriae_session_turns）

batch_process（待处理 ≥ 20 轮触发）
  1. 抽取：LLM 从对话里提取自包含的持久事实（带 主体/关系/客体/起效 可选槽）
  2. 消毒：过滤凭据类敏感内容
  3. 嵌入：智谱 embedding-3（768 维）
  4. 整理：LLM 决定 新建/更新/跳过 observation，实体消歧（向量召回候选 + LLM 判定），写关系
  5. 归纳：按实体把多条观察合成一段认识（独立线程，水位增量）

prefetch（每轮对话前，8 秒硬预算）
  └─ 语义 + 关键词 BM25 + 图谱共现 + insight 四路 → RRF 融合 → MMR 去重 → 注入
```

## 特性

- **四层管线**：抽取 → 整理 → 归纳 → 注入，全链路可观测
- **混合检索**：语义向量 + 中文双字切分 BM25 + 图谱共现 + RRF 融合（可选 MMR 重排）
- **实体消歧**：向量只负责召回候选，「是不是同一个东西」交给 LLM 判定；不用向量近邻做复用兜底
- **零依赖 LLM 基座**：`llm.py` 纯标准库 urllib，流式 + 空闲/总时长双闸超时 + 分级重试
- **纯本地**：数据都在你自己的 PostgreSQL 里，无独立服务进程

## 依赖

| 组件 | 要求 |
|---|---|
| Python | 3.11+ |
| PostgreSQL | 14+，装 `pgvector`（≥ 0.8）与 `pg_trgm` 扩展 |
| Hermes Agent | 作为 MemoryProvider 插件运行 |
| LLM | 任意 OpenAI 兼容接口（抽取 / 整理 / 归纳） |
| Embedding | 智谱 embedding-3（768 维） |

## 安装

1. 用 Hermes 插件命令安装（自动克隆、安全扫描、按 `pyproject.toml` 装依赖，并询问是否把 memoriae 设为 memory provider）：

```bash
hermes plugins install 147ml/memoriae
```

也可以手动克隆到 Hermes 插件目录，自行安装 Python 依赖（插件由 Hermes 按目录加载，不需要 pip 安装插件本体）：

```bash
git clone https://github.com/147ml/memoriae.git "$HERMES_HOME/plugins/memoriae"
pip install psycopg2-binary pgvector requests PyYAML certifi
```

2. 建库（表结构由插件启动时自动创建）：

```sql
CREATE DATABASE memoriae_db;
\c memoriae_db
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
```

3. 在 Hermes 的 `config.yaml` 里配置（用插件命令安装并选了启用 memory provider 时，`memory.provider: memoriae` 已经设好，只补 `memoriae:` 段）：

```yaml
memory:
  provider: memoriae
  memoriae:
    dsn: "postgresql://postgres:password@localhost:5432/memoriae_db"
    extraction_base_url: "https://api.deepseek.com/v1"
    extraction_model: "deepseek-chat"
    extraction_api_key: "sk-..."
    zhipu_api_key: "..."
```

4. 重启 Hermes gateway。

## 配置项

`config.yaml` 的 `memory.memoriae` 段（未写的走默认值）：

| 键 | 默认 | 说明 |
|---|---|---|
| `dsn` | `postgresql://postgres@localhost:5432/memoriae_db` | 数据库连接串；也可用环境变量 `MEMORIAE_DSN` 覆盖 |
| `zhipu_api_key` | 空 | 智谱 embedding key；也读 `.env` / 环境变量 `ZHIPU_API_KEY` |
| `extraction_base_url` | `https://api.deepseek.com/v1` | 抽取 LLM 端点 |
| `extraction_model` | `deepseek-chat` | 抽取模型名 |
| `extraction_api_key` | 空 | LLM key；按端点自动从 `.env` 匹配（`COMMANDCODE_API_KEY` / `OPENCODE_GO_API_KEY` / `DEEPSEEK_API_KEY`） |
| `alert_cmd` | 空 | 告警命令模板（如 `"hermes send -t qqbot {text}"`），未配置只记日志 |
| `reasoning_effort` | `high` | 抽取 / 整理 / 归纳的思考档位（low / high / max）；max 会撑满输出预算导致正文为空 |
| `fallback_base_url` / `fallback_model` / `fallback_api_key` | 空 | 兜底 LLM 通道：主模型重试用尽仍失败时自动切过去；空 = 不启用 |
| `prefetch_max_chars` | 400 | 注入文本总长上限 |
| `prefetch_limit` | 3 | 每轮注入条数上限 |
| `prefetch_summarize` | `false` | 是否让 LLM 综合注入内容（8 秒硬预算，默认关） |
| `keyword_backend` | `bm25` | 关键词路：`bm25` = 中文双字切分；`like` = 整句 LIKE（回退用） |
| `mmr_enabled` | `true` | 注入前是否做 MMR 去重重排 |
| `consolidate_loop_enabled` | `true` | 整理是否走多轮工具循环 |
| `insight_enabled` | `true` | 归纳层开关 |
| `entity_candidate_distance` | 0.30 | 候选实体召回距离门槛 |
| `graph_entity_trigram` | 0.15 | 图谱路字面匹配下限 |
| `graph_entity_distance` | 0.33 | 图谱路向量匹配上限 |

完整键表见 `config.py` 的 `MemoriaeConfig`。

## 提供的工具

| 工具 | 说明 |
|---|---|
| `memoriae_query` | 检索知识库（语义 / 关键词 / 图谱多路，`time_range` 可选 all/day/week/month） |
| `memoriae_submit` | 手动提交一段内容走完整抽取流水线（< 400 字走对话提示词，≥ 400 字走文档提示词并分批整理） |
| `memoriae_queue` | 暂停 / 恢复 / 查看「队列消化」（待处理对话的抽取、整理、归纳） |

## 数据表

| 表 | 用途 |
|---|---|
| `kb_banks` | 记忆库（当前仅 default） |
| `kb_entities` | 实体（768 维向量 + HNSW + aliases） |
| `kb_relations` | 实体关系（`UNIQUE(source_id, target_id, relation_type)`） |
| `kb_observations` | 整理后的观察结论（向量 + entity_ids + seq 水位锚点） |
| `kb_insights` | 归纳结果（一组同实体观察合成的一段认识） |
| `kb_insight_state` | 归纳水位（单行） |
| `memoriae_session_turns` | 待处理对话队列 |
| `kb_pending_turns` | 历史遗留表：仅保留其序列供 session_turns.id 引用，不存数据 |
| `kb_batch_state` | 批处理状态（锁 + 计数器） |
| `kb_injection_log` | 注入日志（含实际注入原文） |
| `kb_fold_*` | 实体归化（别名归一 / 裁决 / 审计）相关表 |

## 开发

```bash
# 离线单测（不连库、不调 API）
python tests/test_lexical_bm25.py
python tests/test_fold_rules.py
python tests/test_loop_consolidation.py
python tests/test_resolve_dispatch.py
python tests/test_resolve_new_chain.py
python tests/test_reliability_guards.py

# 连真库的测试（需要可用的 memoriae_db）
python tests/test_db_savepoint.py
python tests/test_entity_unique.py
python tests/test_fold_e2e.py
python tests/test_schema_fold.py
python tests/test_startup_heal.py

# 运维脚本（均支持干跑）
python migrate.py            # 归化迁移：建表加列补索引
python cleanup.py            # 实体合并清理
python adjudicate.py         # 归化裁决
```

## 许可证

[MIT](LICENSE)
