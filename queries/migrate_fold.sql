-- 白泽实体归化：结构迁移（幂等）
-- 比 schema_fold.sql 多两件事：给现有表加列、补索引。
--
-- 存量库可能手工加过列（与建表脚本漂移过）：
--   因此迁移一律以 information_schema 的实查结果为准（见 migrate.py 的前置核对），
--   本文件只描述增量。

-- ── 1. batch 执行域标识（实体写入级幂等键用）────────────────────
ALTER TABLE kb_batch_state ADD COLUMN IF NOT EXISTS exec_id UUID;

-- ── 2. 软删除列 ────────────────────────────────────────────────
ALTER TABLE kb_entities ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ;
ALTER TABLE kb_entities ADD COLUMN IF NOT EXISTS merged_into UUID;

-- ── 3. 索引 ────────────────────────────────────────────────────
-- 5 处候选查询都会带 deleted_at IS NULL；用部分索引，已删的行不进索引
CREATE INDEX IF NOT EXISTS idx_entities_alive
  ON kb_entities (bank_id, entity_type, name) WHERE deleted_at IS NULL;

-- 回滚要按「某实体在合并之后新增的引用」扫描
CREATE INDEX IF NOT EXISTS idx_relations_target_created
  ON kb_relations (target_id, created_at);
