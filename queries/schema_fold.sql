-- 白泽实体归化：15 张新表（幂等 DDL）
--
-- 只含新表。kb_batch_state.exec_id 与 kb_entities.deleted_at/merged_into
-- 两条 ALTER 在 migrate_fold.sql，单独执行（ALTER 会锁现有表）。
--
-- 枚举一律逐项列出、禁止通配：CHECK (x IN ('a','b',...))。

-- ── 1. 规则版本（单行）────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_rule_version (
  id INT PRIMARY KEY CHECK (id = 1),
  version INT NOT NULL,
  updated_at TIMESTAMPTZ DEFAULT NOW(),
  reason TEXT
);
INSERT INTO kb_fold_rule_version (id, version, reason)
VALUES (1, 1, 'initial') ON CONFLICT DO NOTHING;

-- ── 2. 开关（单行）───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_config (
  bank_id VARCHAR(100) PRIMARY KEY,
  mode VARCHAR(10) NOT NULL DEFAULT 'shadow'
    CHECK (mode IN ('shadow', 'active')),
  fold_rule_version INT NOT NULL DEFAULT 1,
  updated_at TIMESTAMPTZ DEFAULT NOW(),
  updated_by VARCHAR(100)
);
INSERT INTO kb_fold_config (bank_id) VALUES ('default') ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS kb_fold_config_history (
  id BIGSERIAL PRIMARY KEY,
  bank_id VARCHAR(100) NOT NULL,
  mode_from VARCHAR(10),
  mode_to VARCHAR(10) NOT NULL CHECK (mode_to IN ('shadow', 'active')),
  reason TEXT,
  changed_by VARCHAR(100),
  changed_at TIMESTAMPTZ DEFAULT NOW()
);

-- ── 3. 裁决表 ───────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_decision (
  id BIGSERIAL PRIMARY KEY,
  bank_id VARCHAR(100) NOT NULL,
  entity_type VARCHAR(50) NOT NULL,
  fold_key TEXT NOT NULL,
  fold_rule_version INT NOT NULL,
  verdict VARCHAR(20) NOT NULL
    CHECK (verdict IN ('allow_merge', 'allow_create', 'deny_merge', 'force_review')),
  approved_entity_id UUID REFERENCES kb_entities(id),
  diff_classes TEXT[],
  sample_audit_ids BIGINT[],
  evidence JSONB,
  decided_by VARCHAR(30),
  decided_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW(),
  status VARCHAR(20) NOT NULL DEFAULT 'open'
    CHECK (status IN ('open', 'resolved', 'skipped')),
  -- verdict × status 合法组合
  CHECK (
    (verdict = 'force_review' AND status = 'open')
    OR (verdict IN ('allow_merge', 'allow_create', 'deny_merge') AND status = 'resolved')
    OR status = 'skipped'
  ),
  -- allow_merge 必须有 approved 实体，其余必须为空
  CHECK (
    (verdict = 'allow_merge' AND approved_entity_id IS NOT NULL)
    OR (verdict <> 'allow_merge' AND approved_entity_id IS NULL)
  ),
  UNIQUE (bank_id, entity_type, fold_key, fold_rule_version)
);
CREATE INDEX IF NOT EXISTS idx_fold_decision_lookup
  ON kb_fold_decision (bank_id, entity_type, fold_key, fold_rule_version);

CREATE TABLE IF NOT EXISTS kb_fold_decision_history (
  id BIGSERIAL PRIMARY KEY,
  decision_id BIGINT REFERENCES kb_fold_decision(id),
  decision_bank_id VARCHAR(100) NOT NULL,
  decision_entity_type VARCHAR(50) NOT NULL,
  decision_fold_key TEXT NOT NULL,
  decision_fold_rule_version INT NOT NULL,
  old_verdict VARCHAR(20),
  new_verdict VARCHAR(20) NOT NULL,
  old_approved_entity_id UUID,
  new_approved_entity_id UUID,
  old_status VARCHAR(20),
  new_status VARCHAR(20) NOT NULL,
  evidence_snapshot JSONB,
  decided_by VARCHAR(30),
  decided_at TIMESTAMPTZ DEFAULT NOW(),
  fold_rule_version INT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fold_decision_history_pk
  ON kb_fold_decision_history (decision_bank_id, decision_entity_type, decision_fold_key);

-- ── 4. 审计（committed-only，append-only）──────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_audit (
  id BIGSERIAL PRIMARY KEY,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  mode VARCHAR(10) NOT NULL CHECK (mode IN ('shadow', 'active')),
  channel VARCHAR(20) NOT NULL
    CHECK (channel IN ('case_only', 'guardable', 'protected', 'none')),
  action VARCHAR(40) NOT NULL CHECK (action IN (
    -- 判定/复用
    'would_merge_case', 'would_merge_guarded', 'would_merge_pending',
    'reused', 'create_new', 'endpoint_hit',
    -- 裁决
    'decision_allow_create', 'decision_override', 'decision_deny',
    'decision_force_review', 'decision_resolved',
    -- 保护/异常
    'protected_collision', 'use_id_invalid', 'bank_mismatch', 'type_mismatch',
    'soft_deleted_hit',
    'conflict_type', 'conflict_exact_multi', 'conflict_alias_multi',
    'conflict_alias_owner', 'conflict_alias_canonical', 'conflict_alias_type',
    'conflict_multi', 'conflict_guard_missing', 'conflict_guard_stale',
    'conflict_decision_open', 'conflict_soft_deleted',
    -- 合并
    'merge_attach', 'merge_fusing', 'merge_rebind', 'merge_relation_retarget',
    'merge_entity_ids_rewrite', 'merge_alias_merge', 'merge_soft_delete',
    'merge_backup_written',
    -- 运维
    'mode_switch_active', 'mode_switch_shadow', 'rollback_attach',
    'rollback_fusing', 'rollback_blocked', 'backup_prepared', 'backup_orphan',
    'config_malformed', 'review_resolved', 'replay_resolved', 'deadletter_created'
  )),
  hit_layer VARCHAR(20)
    CHECK (hit_layer IS NULL OR hit_layer IN
           ('canonical', 'alias', 'case_only', 'fold', 'use_id', 'cache', 'endpoint', 'none')),
  raw_name VARCHAR(200),
  fold_key TEXT,
  final_entity_id UUID,
  candidates JSONB
    CHECK (candidates IS NULL OR jsonb_typeof(candidates) = 'array'),
  candidate_count INT NOT NULL DEFAULT 0 CHECK (candidate_count >= 0),
  truncated BOOLEAN NOT NULL DEFAULT FALSE,
  source_fact JSONB,               -- {raw_name, entity_type, fact_text(前200字)}
  type_wanted VARCHAR(50),
  type_hit VARCHAR(50),
  alias_before TEXT,
  alias_after TEXT,
  alias_written BOOLEAN NOT NULL DEFAULT FALSE,
  exec_id UUID NOT NULL,           -- 本次运行身份：batch=kb_batch_state.exec_id，
                                   -- cleanup=cleanup_state.run_id，其余入口=各自 uuid4
  attempt_id TEXT,                 -- 仅诊断
  idempotency_key TEXT NOT NULL,
  fold_rule_version INT NOT NULL,
  backup_id BIGINT,
  merge_event_id UUID,
  review_request JSONB,
  review_output JSONB,
  review_model VARCHAR(100),
  review_prompt_version VARCHAR(50),
  UNIQUE (idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_fold_audit_created ON kb_fold_audit (created_at);
CREATE INDEX IF NOT EXISTS idx_fold_audit_exec ON kb_fold_audit (exec_id);
CREATE INDEX IF NOT EXISTS idx_fold_audit_version ON kb_fold_audit (fold_rule_version);
CREATE INDEX IF NOT EXISTS idx_fold_audit_merge ON kb_fold_audit (merge_event_id);

-- ── 5. 审计事件（rollback / 对账，不占幂等键）─────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_audit_event (
  id BIGSERIAL PRIMARY KEY,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  exec_id UUID,
  idempotency_key TEXT,            -- 可空、仅诊断回指，不参与唯一约束
  event_type VARCHAR(30) NOT NULL CHECK (event_type IN (
    'rolled_back', 'orphan_file', 'reconcile_committed', 'reconcile_rolled_back',
    'decision_resolved', 'backup_orphan', 'merge_closed', 'cleaned'
  )),
  detail JSONB,
  related_audit_id BIGINT
);
CREATE INDEX IF NOT EXISTS idx_fold_audit_event_type ON kb_fold_audit_event (event_type);

-- ── 6. 挂起队列（U）──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_unresolved (
  id BIGSERIAL PRIMARY KEY,
  bank_id VARCHAR(100) NOT NULL,
  entity_type VARCHAR(50),
  raw_name VARCHAR(200) NOT NULL,
  fold_key TEXT,
  reason VARCHAR(30) NOT NULL CHECK (reason IN (
    'bank_mismatch', 'type_mismatch', 'conflict_exact_multi', 'conflict_alias_multi',
    'alias_conflict', 'conflict_guard_missing', 'conflict_guard_stale',
    'conflict_decision_open', 'conflict_multi', 'conflict_type',
    'conflict_alias_type', 'conflict_soft_deleted',
    'multi_approved_conflict', 'replay_pending', 'other'
  )),
  hit_layer VARCHAR(20),
  source_fact JSONB,
  exec_id UUID,
  decision_ref BIGINT REFERENCES kb_fold_decision(id),
  status VARCHAR(20) NOT NULL DEFAULT 'open'
    CHECK (status IN ('open', 'replayed', 'closed')),
  created_at TIMESTAMPTZ DEFAULT NOW(),
  resolved_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_fold_unresolved_status
  ON kb_fold_unresolved (status, created_at);
CREATE INDEX IF NOT EXISTS idx_fold_unresolved_reason ON kb_fold_unresolved (reason);
CREATE INDEX IF NOT EXISTS idx_fold_unresolved_decision ON kb_fold_unresolved (decision_ref);

-- ── 7. 运维 dead-letter ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_deadletter (
  id BIGSERIAL PRIMARY KEY,
  kind VARCHAR(40) NOT NULL CHECK (kind IN (
    'config_malformed', 'backup_orphan', 'replay_failed',
    'alias_migration_conflict', 'type_backfill_skipped', 'other'
  )),
  payload JSONB,
  source_fact JSONB,
  entity_type VARCHAR(50),
  created_at TIMESTAMPTZ DEFAULT NOW(),
  status VARCHAR(20) NOT NULL DEFAULT 'open'
    CHECK (status IN ('open', 'ack', 'closed')),
  note TEXT
);

-- ── 8. 独立 alias 表 ────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_entity_alias (
  bank_id VARCHAR(100) NOT NULL,
  entity_type VARCHAR(50) NOT NULL,
  alias_name VARCHAR(200) NOT NULL,
  entity_id UUID NOT NULL REFERENCES kb_entities(id),
  source VARCHAR(20) NOT NULL DEFAULT 'fold'
    CHECK (source IN ('fold', 'hit_layer', 'migration', 'manual')),
  created_at TIMESTAMPTZ DEFAULT NOW(),
  invalidated_at TIMESTAMPTZ,
  invalidated_by VARCHAR(100),
  PRIMARY KEY (bank_id, entity_type, alias_name),
  CHECK (alias_name <> '')
);
CREATE INDEX IF NOT EXISTS idx_entity_alias_entity ON kb_entity_alias (entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_alias_name ON kb_entity_alias (bank_id, alias_name);

-- ── 9. cleanup 运行身份（单行）───────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_cleanup_state (
  id INT PRIMARY KEY CHECK (id = 1),
  run_id UUID NOT NULL,
  started_at TIMESTAMPTZ DEFAULT NOW(),
  component_count INT NOT NULL DEFAULT 0,
  status VARCHAR(20) NOT NULL DEFAULT 'idle'
    CHECK (status IN ('idle', 'running', 'done', 'failed')),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- ── 10. before-image manifest（每分量一行）───────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_backup (
  id BIGSERIAL PRIMARY KEY,
  exec_id UUID NOT NULL,
  cleanup_run_id UUID NOT NULL,
  component_idx INT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  file_path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  row_counts JSONB,
  id_mapping JSONB,
  fold_rule_version INT NOT NULL,
  state VARCHAR(20) NOT NULL DEFAULT 'prepared'
    CHECK (state IN ('prepared', 'consumed', 'restored', 'orphan')),
  merge_event_id UUID NOT NULL,
  UNIQUE (merge_event_id),
  UNIQUE (cleanup_run_id, component_idx)
);
CREATE INDEX IF NOT EXISTS idx_fold_backup_exec ON kb_fold_backup (exec_id);

-- ── 11. merge 幂等日志 ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_merge_log (
  id BIGSERIAL PRIMARY KEY,
  merge_event_id UUID NOT NULL UNIQUE,
  survivor_id UUID NOT NULL REFERENCES kb_entities(id),
  merged_id UUID NOT NULL REFERENCES kb_entities(id),
  backup_id BIGINT REFERENCES kb_fold_backup(id),
  exec_id UUID NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  status VARCHAR(20) NOT NULL DEFAULT 'active'
    CHECK (status IN ('active', 'closed')),
  parent_merge_event_id UUID
);

-- ── 12. 规则版本回填断点（单行）─────────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_bump_state (
  id INT PRIMARY KEY CHECK (id = 1),
  from_version INT NOT NULL,
  to_version INT NOT NULL,
  last_audit_id BIGINT NOT NULL DEFAULT 0,
  status VARCHAR(20) NOT NULL DEFAULT 'running'
    CHECK (status IN ('running', 'done', 'failed')),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- ── 13. shadow 对照（旁路模拟结果）───────────────────────────────
CREATE TABLE IF NOT EXISTS kb_fold_shadow_diff (
  id BIGSERIAL PRIMARY KEY,
  exec_id UUID NOT NULL,
  turn_id BIGINT,
  action_idx INT NOT NULL DEFAULT 0,   -- 同批跨 chunk 会重复写，靠它区分
  raw_name VARCHAR(200) NOT NULL,
  entity_type VARCHAR(50) NOT NULL,
  channel VARCHAR(20) NOT NULL
    CHECK (channel IN ('case_only', 'guardable', 'protected', 'none')),
  fold_key TEXT,
  current_entity_id UUID,
  shadow_entity_id UUID,
  current_action VARCHAR(30),
  shadow_action VARCHAR(30),
  diff_class VARCHAR(30),
  strata JSONB,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  UNIQUE (exec_id, action_idx, raw_name, entity_type)
);
CREATE INDEX IF NOT EXISTS idx_fold_shadow_exec ON kb_fold_shadow_diff (exec_id);
CREATE INDEX IF NOT EXISTS idx_fold_shadow_class
  ON kb_fold_shadow_diff (channel, diff_class);
CREATE INDEX IF NOT EXISTS idx_fold_shadow_created
  ON kb_fold_shadow_diff (created_at);
