-- Memoriae (白泽) 建表 SQL — 10 tables, idempotent (IF NOT EXISTS)
-- Facts are transient (not stored). Only observations persist.

CREATE TABLE IF NOT EXISTS kb_banks (
  id VARCHAR(100) PRIMARY KEY,
  name VARCHAR(200),
  mission TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
INSERT INTO kb_banks (id, name) VALUES ('default', '默认记忆库') ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS kb_entities (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100) REFERENCES kb_banks(id),
  name VARCHAR(200) NOT NULL,
  entity_type VARCHAR(50),
  aliases TEXT[],
  metadata JSONB,
  embedding vector(768),
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_entities_embedding ON kb_entities USING hnsw (embedding vector_cosine_ops);

-- 实体「同名唯一」：同一 bank 下未软删的实体，名字（忽略大小写）只能有一条。
--   * 谓词取 deleted_at IS NULL —— 软删的墓碑是「已并进别人」的历史行，
--     让它们参与唯一会挡住「删掉旧行再重建同名」的正常流程。
--   * 键取 lower(name)：白泽的实体身份就是名字（Acme / acme 是同一条），
--     entity_type 只是自由词，不参与唯一。db 层没有约束时，两批并发解析同一个
--     新名字会各 INSERT 一条 —— 靠这个索引让后到的一方撞冲突、重查复用。
--   * deleted_at 由 migrate_fold.sql / migrate.py 补，全新库跑本脚本时该列可能
--     还不存在，所以先探列再建索引（否则整段建表脚本会因缺列回滚，插件起不来）。
--     迁移跑完后的下一次启动会自动补建。
--   * 存量若有未删同名组，建索引会 unique_violation：只告警并跳过，绝不自动删
--     实体（删数据不是建表脚本该做的决定），清理后重启自动补建。
DO $$
DECLARE
  dup_names TEXT;
BEGIN
  IF EXISTS (
    SELECT 1 FROM pg_attribute a
    WHERE a.attrelid = to_regclass('kb_entities')
      AND a.attname = 'deleted_at'
      AND NOT a.attisdropped
  ) THEN
    BEGIN
      CREATE UNIQUE INDEX IF NOT EXISTS uniq_entities_bank_lower_name
        ON kb_entities (bank_id, lower(name)) WHERE deleted_at IS NULL;
    EXCEPTION WHEN unique_violation THEN
      SELECT string_agg(n, ', ') INTO dup_names FROM (
        SELECT lower(name) AS n
        FROM kb_entities
        WHERE deleted_at IS NULL
        GROUP BY lower(name)
        HAVING count(*) > 1
        ORDER BY 1
        LIMIT 5
      ) d;
      RAISE WARNING 'kb_entities 存在未删同名组（%），uniq_entities_bank_lower_name 未建；清理后重启会自动补建',
        COALESCE(dup_names, '(取名字失败)');
    END;
  ELSE
    RAISE NOTICE 'kb_entities 还没有 deleted_at 列（迁移未跑），本次跳过 uniq_entities_bank_lower_name';
  END IF;
END $$;

CREATE TABLE IF NOT EXISTS kb_relations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100) REFERENCES kb_banks(id),
  source_id UUID REFERENCES kb_entities(id),
  target_id UUID REFERENCES kb_entities(id),
  relation_type VARCHAR(50),
  metadata JSONB,
  valid_from TIMESTAMPTZ,
  valid_until TIMESTAMPTZ,
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS kb_observations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100) REFERENCES kb_banks(id),
  content TEXT,
  evidence JSONB,
  proof_count INT DEFAULT 1,
  freshness VARCHAR(20) DEFAULT 'new',
  evolution JSONB,
  embedding vector(768),
  entity_ids UUID[],
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_obs_content ON kb_observations USING gin(to_tsvector('simple', content));
CREATE INDEX IF NOT EXISTS idx_obs_embedding ON kb_observations USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_obs_entities ON kb_observations USING gin(entity_ids);

-- Pending turns queue (persisted, survives restart)
CREATE TABLE IF NOT EXISTS kb_pending_turns (
  id SERIAL PRIMARY KEY,
  user_content TEXT NOT NULL,
  assistant_content TEXT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  processed BOOLEAN DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_pending_unprocessed ON kb_pending_turns (id) WHERE processed = FALSE;

-- Batch processing state (persisted, survives restart)
CREATE TABLE IF NOT EXISTS kb_batch_state (
    id INTEGER PRIMARY KEY DEFAULT 1,
    turn_count INTEGER DEFAULT 0,
    last_batch_time TIMESTAMPTZ DEFAULT NOW(),
    processing BOOLEAN DEFAULT FALSE,
    started_at TIMESTAMPTZ,
    CONSTRAINT single_row CHECK (id = 1)
);
INSERT INTO kb_batch_state (id, turn_count, last_batch_time) VALUES (1, 0, NOW()) ON CONFLICT DO NOTHING;

-- Injection log (each prefetch injection)
CREATE TABLE IF NOT EXISTS kb_injection_log (
  id SERIAL PRIMARY KEY,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  query TEXT,
  obs_count INT DEFAULT 0,
  obs_ids TEXT,
  injected_content TEXT
);
CREATE INDEX IF NOT EXISTS idx_injection_log_created ON kb_injection_log (created_at);

-- ═══════════════════════════════════════════════════════════════════
-- v1.3.0 知识图谱升级迁移（全部幂等，每次启动由 ensure_schema() 执行）
-- ═══════════════════════════════════════════════════════════════════

-- kb_relations：双时态两列（存量表靠 IF NOT EXISTS 建表不会改结构，必须 ALTER）
ALTER TABLE kb_relations ADD COLUMN IF NOT EXISTS valid_from TIMESTAMPTZ;
ALTER TABLE kb_relations ADD COLUMN IF NOT EXISTS valid_until TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS idx_relations_valid ON kb_relations (valid_from, valid_until);
CREATE INDEX IF NOT EXISTS idx_relations_source ON kb_relations (source_id);
CREATE INDEX IF NOT EXISTS idx_relations_target ON kb_relations (target_id);

-- 边去重：同一对实体 + 同一谓词只留一条（PG 不支持 ADD CONSTRAINT IF NOT EXISTS）
-- 存量库若已有重复三元组，直接 ADD CONSTRAINT 会抛 unique_violation，
-- 而 execute_script 是单事务——一条失败整个脚本回滚，连新表都建不出来、插件起不来。
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'uq_relations_triple') THEN
    BEGIN
      ALTER TABLE kb_relations
        ADD CONSTRAINT uq_relations_triple UNIQUE (source_id, target_id, relation_type);
    EXCEPTION WHEN unique_violation THEN
      RAISE NOTICE 'kb_relations 存在重复三元组，按 ctid 保留最早一条后再建唯一约束';
      DELETE FROM kb_relations a
        USING kb_relations b
        WHERE a.ctid > b.ctid
          AND a.source_id = b.source_id
          AND a.target_id = b.target_id
          AND a.relation_type = b.relation_type;
      ALTER TABLE kb_relations
        ADD CONSTRAINT uq_relations_triple UNIQUE (source_id, target_id, relation_type);
    END;
  END IF;
END $$;

-- 归纳水位：observation.id 是 UUID 不能当水位，加自增 seq（存量行自动回填）
ALTER TABLE kb_observations ADD COLUMN IF NOT EXISTS seq BIGSERIAL;
CREATE INDEX IF NOT EXISTS idx_obs_seq ON kb_observations (seq);

-- 归纳结果表（独立表，不与 observation 混）
CREATE TABLE IF NOT EXISTS kb_insights (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  bank_id VARCHAR(100) REFERENCES kb_banks(id),
  content TEXT,
  embedding vector(768),
  source_obs_ids UUID[],
  entity_ids UUID[],
  proof_count INT DEFAULT 1,
  evolution JSONB,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_insights_embedding ON kb_insights USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_insights_entities ON kb_insights USING gin(entity_ids);

-- 归纳水位（单行）
CREATE TABLE IF NOT EXISTS kb_insight_state (
  id INTEGER PRIMARY KEY DEFAULT 1,
  last_observation_id BIGINT DEFAULT 0,
  last_run_at TIMESTAMPTZ,
  CONSTRAINT single_row_insight CHECK (id = 1)
);
-- 首次建表时把水位对齐到当前最大 seq：只处理增量，不为存量 1000+ 条观察
-- 重复付费合成。已存在的行不动（否则每次启动都会把水位重置）。
INSERT INTO kb_insight_state (id, last_observation_id)
SELECT 1, COALESCE((SELECT MAX(seq) FROM kb_observations), 0)
WHERE NOT EXISTS (SELECT 1 FROM kb_insight_state WHERE id = 1);

-- memoriae_session_turns：历史上手工建的表，schema.sql 里一直没有定义。
-- 新建库必须能建出来，否则整条 batch 链路直接失败。
CREATE TABLE IF NOT EXISTS memoriae_session_turns (
  id SERIAL PRIMARY KEY,
  user_content TEXT NOT NULL,
  assistant_content TEXT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  processed BOOLEAN DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_session_turns_unprocessed
  ON memoriae_session_turns (id) WHERE processed = FALSE;

-- ⚠️ kb_pending_turns 是早期遗留表（当前 0 行），但 memoriae_session_turns.id 的
-- 默认值仍引用 kb_pending_turns_id_seq。删表会连带删序列，导致 batch 插入失败。
-- 保留定义，不要删。

-- 队列暂停开关（memoriae_queue 工具 / engine.queue_control 控制）：
-- TRUE = 停止消化队列（新 turn 照常入队，batch / insight 都不跑），直到 resume。
ALTER TABLE kb_batch_state ADD COLUMN IF NOT EXISTS paused BOOLEAN DEFAULT FALSE;

