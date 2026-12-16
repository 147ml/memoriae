# 更新日志

## v1.4.1（2026-12-17）

### 队列暂停 + 入队过滤

- 新增 `memoriae_queue` 工具（pause / resume / status）与 `kb_batch_state.paused` 开关：暂停后新对话照常入队，但抽取 / 整理 / 归纳都不跑，恢复后继续。
- `sync_turn` 入队过滤：只收「用户说的话 + 助手最后回复」；机器消息（异步委托回报、后台进程通知、cron 提示、系统通知等）整轮不进；用户消息里系统拼接的尾巴（User correction / Gateway origin）截掉。

### reasoning_effort 可配置 + LLM 兜底

- `reasoning_effort` 改为配置键（默认 `high`，原硬编码 `max`）。
- 新增兜底通道配置 `fallback_base_url` / `fallback_model` / `fallback_api_key`：主模型重试用尽仍失败时自动切过去再跑一轮。
- 正文为空且无工具调用纳入重试（以前 `LLMEmpty` 在重试循环之外才抛，等于零重试）。
- LLM 失败 / 切换兜底走 `alert_cmd` 告警，同 key 10 分钟内只发一次。

## v1.4.0（2026-11-10）

### LLM 调用收敛到统一基座

- `llm.py`：零依赖（标准库 urllib）的流式文本调用基座。空闲 180s / 总时长 30min 双闸超时、重试分级（4xx 不重试、429 长退避、5xx 与网络短退避）；`LLMEmpty`（模型确实回了空正文）与调用失败分开。
- provider 差异收进 `ProviderSpec`：`thinking_style`（reasoning_effort / thinking / auto）、`max_tokens_key`、`ssl_context`、`proxy_url` / `disable_proxy`。`__init__.py` 按 `http_proxy` 白名单构造 spec：命中走代理，未命中强制直连；SSL 用「certifi + 系统证书库」合并 context。
- 四处调用统一走 `chat_text(spec, model, messages, ...)`：抽取、整理、归纳、prefetch 摘要。不再依赖 openai SDK。
- prefetch 摘要显式 `idle_timeout=6, total_timeout=7, retries=1`——8 秒硬预算下重试只能 1 次，默认 3 次会把预算撑爆。
- 失败语义不变：抽取 / 整理 / 归纳任一次失败都抛异常、不返回空结构；整理层的 `count=0` 只在真 0 动作时出现。

## v1.3.1（2026-11-10）

### LLM 调用改为流式 + 空闲超时

- 新增 `llm.py`：统一的 `stream_text()`，走 `stream=True` 累积正文。
- **超时语义变了**：非流式下 `timeout` 等于「整个请求的总用时上限」——上游挂起时一个字都不回，只能干等到超时。改成流式后，read timeout 变成「两次数据之间的最大间隔」：连续 180 秒没有任何数据才判失败，只要有输出就一直跑。
- 连接超时 30 秒、写 60 秒；单次调用总时长兜底 30 分钟（防「一直在吐但吐不完」）；思考内容（`reasoning_content`）也计入「有输出」，不会因为长时间思考被误杀。
- 三处调用（抽取 / 整理 / 归纳）统一走 `llm.stream_text`。
- 离线测试的 fake client 全部支持 `stream=True`。

## v1.3.0（2026-11-09）

### 一、抽取层：事实带结构

- `batch_extract.txt` 输出加 `subject / predicate / object / since` 四个可空槽。
- `extraction.py` 解析四槽并做类型校验；**解析失败不再静默返回空数组**——原来「解析失败」和「确实没事实」都返回 `[]`，上层一律标 processed，整批 20 轮对话永久丢失。现在失败会抛异常，留待重试。

### 二、整理层：关系落库

- `kb_relations` 加 `valid_from` / `valid_until`，补 `UNIQUE(source_id, target_id, relation_type)` + 两端索引。
- `consolidate.txt` 加 `relations` 说明、`use_id` 候选复用、多实体示例；已有观察带上 `entity_ids` 供合并判断。
- `consolidation.py`：CREATE **和 UPDATE** 都写关系（常态路径是 UPDATE）；事实行带上四槽与该条的候选实体。
- 实体消歧：LLM 根据候选实体（fact 向量召回，0.30 / top-5）判定 `use_id` 复用或新建。
  - **不用向量近邻兜底**：实测只差一两个字母的两个名字余弦距离 < 0.1，会被误判成同一实体，把两个节点合成一个、关系变自环。改为同名精确兜底。
  - 关系端点若未出现在 `entities` 里（模型偶尔漏列），补解析后再写。
- 实体名从逐个 `embed_one` 改为整批一次 `embed()`，一批约 20+ 次调用压到 1 次。
- `since` 解析失败落 NULL，不让中文月份把整批打挂。
- 关系端点支持 `"A 和 B"` 这类合并写法，拆成多条关系（不做子串模糊匹配，避免误扩）。

### 三、归纳层：`kb_insights`（新增）

- 新表 `kb_insights`（content / embedding 768 / source_obs_ids / entity_ids / proof_count / evolution）+ `kb_insight_state` 水位表。
- `kb_observations.seq BIGSERIAL` 作为水位锚点（observation.id 是 UUID，不能当水位）。
- `insight.py`：水位之后新增观察 ≥ 20 条才触发；按实体分组，组内 ≥ 3 条才合成；同实体已有 insight 原地更新、旧内容进 `evolution`。
- 挂在 batch 成功结束、计数器重置**之后**的独立 daemon 线程，不占 batch 锁、失败只记日志——不影响任何 turn 的处理状态。

### 四、接线层：图信号进每轮注入

- `prefetch()` 候选由「语义 TOP-5」扩为「语义 + 关键词 + 图谱共现 + insight」RRF 融合，复用本次已算好的 query 向量，**零新增 embedding 调用**、零新增 LLM 调用。
- 实体匹配改为混合式：字面 trigram（`graph_entity_trigram=0.15`）+ 向量近邻（`graph_entity_distance=0.33` / top-3），两路并集。
- `retrieval.py` 拆出 `search_with_vector()`，prefetch 走它避免二次 embed；`search()` 保持原样供 `memoriae_query`。
- `kb_injection_log.obs_ids` 加 `obs:` / `ins:` 前缀区分来源。
- 接上此前没被使用的配置键 `prefetch_limit`。

### 修复与基础设施

- `config.py` 的 `.env` 读取：原来只取第一个存在的文件会拿到空壳，改为合并读取全部候选。
- `schema.sql` 补上历史缺失的 `memoriae_session_turns` 定义（新建库否则整条 batch 链路失败）；`kb_pending_turns` 保留不删——`memoriae_session_turns.id` 的默认值仍引用它的序列。
- 离线单测：抽取四槽解析、整理关系落库、归纳水位、失败分支。

### 修复

- **抽取空响应**：`if not content: continue` 用完两次后函数隐式 `return None`，上层当「0 facts」标 processed → 整批 20 轮永久丢。改为抛 `ValueError`。
- **整理失败**：`_llm_consolidate` 两次失败返回 `{"actions": []}`，count=0 被当正常 → 本批事实全丢。改为抛异常，走 `consolidation_ok=False` 留待重试。
- **归纳水位**：原来无条件推进到 `max(seq)`，合成失败 / 被组数上限截断 / 组内截断的观察永久跳过。改为记录「最早未处理 seq」，水位只能停到它之前；并加 `WHERE last_observation_id < %s` 条件更新防并发回退。
- **schema 唯一约束**：存量库若有重复三元组，`ADD CONSTRAINT` 抛错会让整个建表脚本回滚、插件起不来。加 `EXCEPTION WHEN unique_violation` + 按 ctid 去重后重建。
- **消毒**：`_sanitize_facts` 改为扫描正文与四个结构槽；删掉 `batch_process` 里的内联副本，统一调它（原来密钥写进 subject/object 会直接入库）。
- **prefetch 被语义饿死**：原来语义路先占满 `prefetch_limit` 条，图谱/insight 永远进不来，且没走 RRF。改为统一走 `search_with_vector(top_k=max(limit*3,10))` 的 RRF 融合结果，纯语义只在 searcher 不可用时兜底。
- **insight 并发**：加非阻塞锁，同一时刻只有一个归纳线程；`db.py` 加 `_closed`，关闭后 `pool` 不再懒重建（否则在跑的线程会把刚关的池悄悄建回来）。
- **首水位**：schema 首次插入时对齐 `MAX(seq)`，存量观察不重复付费合成。
- **其他**：`use_id` 校验加 `bank_id` 条件；`prefetch_summarize` 默认改 False；`config.from_yaml` 的 yaml 路径改为「读到 memoriae 段才算命中」；insight 同实体更新时 `source_obs_ids` 改并集（证据链只增不减）；多实体观察按组大小降序分配，每条观察只进一个组（避免重复付费合成）。
- **新增失败分支测试**：抽取空响应抛异常、整理坏 JSON 抛异常、归纳失败水位不越过、水位更新带并发条件、组数超限水位停在前。

### 已知待办

- 实体分裂（如「Alpha」/「AlphaX」/「Alpha 模块」）需**别名归一**，不是调阈值能解决的，单独立项。
- `kb_insights` 的检索阈值暂复用 `prefetch_distance_threshold`，实测后可能需独立配置。
- `kb_injection_log.obs_count` 现为「注入条目数」（含 ins: 条目），列名沿用旧的不改，语义在代码注释里写明。
- 候选实体召回用 fact 向量（阈值 0.30），与「实体名两两距离 0.25」不是同一口径——名字向量要等 LLM 返回后才算得出，时序上无法前置。0.30 尚无实测支撑，需跑一段后按日志调。

## v1.2.0（2026-08-31）

### 新增：prefetch 过滤 LLM 获得最近三轮对话上下文

过滤/综合记忆的 LLM（`_summarize_prefetch`）此前只能看到「当前问题 + 5 条记忆」，现在注入「最近三轮的用户提问 + 助手最终回答」作为语境：

- 新增 `MemoriaeEngine._recent_turns_context(limit=3, max_chars=400, current_query)`：从 `memoriae_session_turns` 取最近 3 轮（时间正序，每条截断 400 字符）。
- prefetch 调用点在 `sync_turn` 之前，表尾天然是上一轮；防御逻辑：若最新一条 user_content 恰好等于当前 query（时序竞争），跳过它再取 3 条。
- `prefetch_summarize.txt` 增加「最近对话上下文」区块，规则改为先结合上下文逐条判断相关性，话题切换后旧话题记忆视为不相关；无历史时注入占位提示。
- 查询失败/无历史自动回退，不阻塞 prefetch。

## v1.1.0（2026-08-09）

### 新增：手动提交工具 memoriae_submit

- 新增 `MemoriaeEngine.submit(content)`：单条内容 → LLM 抽取 → 消毒 → 嵌入 → 整理，立即入库，不走 session_turns 队列。
- 消毒逻辑抽取为模块级 `_sanitize_facts()`（规则与 batch_process 一致，复用）。
- `config.py` 支持 Windows AppData 路径（`%LOCALAPPDATA%\hermes\config.yaml`）。

### 已知待办

- `memoriae_query` 与 `kb_query` 功能有重叠，待梳理。

## v1.0.0（2026-05-12）

### 初始发布 — 首版集成完成

- **sync_turn 自动写入**：每轮对话后异步抽取事实 → embedding → 入库（PostgreSQL + pgvector）。
- **prefetch 自动注入**：语义搜索相关记忆，5 轮去重窗口，寒暄过滤。
- **实体解析**：全称 → 简称自动映射（pg_trgm + 字符覆盖双重策略），写入 aliases。
- **多路检索**：语义向量 + 关键词 + 图谱遍历 + RRF 融合（`kb_query` 工具）。
- **Consolidation 提炼引擎**：LLM 批量决策，20 轮/1 小时触发，observation 带证据链。

### 基础设施

- 基础表（kb_banks / kb_entities / kb_relations / kb_facts / kb_observations；kb_facts 后来改为瞬态、不再落库）。
- HNSW 索引 @ 2000 维（pgvector 0.6.0）。
- MemoryProvider 插件体系，纯本地运行，无独立进程。

### 修复与优化

- 修复 `RETURNING` 不 commit 导致回滚的高危 bug。
- 实体解析 trigram 阈值经 10 组测试确定为 0.25。
- 中文简称识别：字符全覆盖 + 长度比 ≤ 60% 自动归并。
