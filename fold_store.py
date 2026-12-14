"""归化持久层：配置 / 审计 / 挂起 / 裁决 / shadow 对照的读写。

设计约束：
  * 所有写都必须在一个 `db.transaction()` 作用域内调用，或在调用方保证的短事务中；
    本模块**不自己开事务**，也不 commit。
  * 审计是 committed-only、append-only：只 INSERT，永不 UPDATE。
  * 幂等键冲突一律 `ON CONFLICT DO NOTHING`（重试检测先查后写）。

本模块不判断业务语义，只负责存取；状态机在 consolidation 里。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

__all__ = ["FoldConfig", "FoldStore", "ShadowRow"]


@dataclass
class FoldConfig:
    mode: str = "off"          # off / shadow / active
    version: int = 1
    fresh: bool = True         # 是否读到真实配置行


@dataclass
class ShadowRow:
    """旁路模拟的一行结果，落 kb_fold_shadow_diff。"""
    raw_name: str
    entity_type: str
    channel: str = "none"
    fold_key: str | None = None
    current_entity_id: str | None = None
    shadow_entity_id: str | None = None
    current_action: str = "create_new"
    shadow_action: str = "create_new"
    diff_class: str | None = None
    action_idx: int = 0
    turn_id: int | None = None
    strata: dict = field(default_factory=dict)


class FoldStore:
    """薄封装：所有方法都只调 db.execute，不持有连接。"""

    def __init__(self, db):
        self._db = db

    # ── 配置 ────────────────────────────────────────────────────
    def get_config(self, bank_id: str = "default") -> FoldConfig:
        """读开关。表不存在时返回 off —— 即「未启用归化」，与现状完全一致。"""
        try:
            rows = self._db.execute(
                "SELECT mode, fold_rule_version FROM kb_fold_config WHERE bank_id = %s",
                (bank_id,),
            )
        except Exception:
            # 迁移还没跑 = 功能未启用。这里必须静默降级，不能因为没建表就打断入库。
            logger.debug("kb_fold_config 不可读，按未启用处理")
            return FoldConfig(mode="off", fresh=False)
        if not rows:
            return FoldConfig(mode="off", fresh=False)
        return FoldConfig(
            mode=str(rows[0]["mode"]),
            version=int(rows[0]["fold_rule_version"]),
        )

    def get_rule_version(self) -> int:
        try:
            rows = self._db.execute("SELECT version FROM kb_fold_rule_version WHERE id = 1")
            return int(rows[0]["version"]) if rows else 1
        except Exception:
            return 1

    # ── 审计 ────────────────────────────────────────────────────
    def write_audit(self, row: dict) -> None:
        """写一条 committed 审计。

        row 必须含：mode / channel / action / exec_id / idempotency_key / fold_rule_version。
        candidates 只接受 list（DDL 有 jsonb_typeof 约束）。
        """
        candidates = row.get("candidates")
        payload = {
            "mode": row["mode"],
            "channel": row["channel"],
            "action": row["action"],
            "hit_layer": row.get("hit_layer"),
            "raw_name": row.get("raw_name"),
            "fold_key": row.get("fold_key"),
            "final_entity_id": row.get("final_entity_id"),
            "candidates": json.dumps(candidates, ensure_ascii=False) if candidates is not None else None,
            "candidate_count": int(row.get("candidate_count") or 0),
            "truncated": bool(row.get("truncated")),
            "source_fact": json.dumps(row.get("source_fact") or {}, ensure_ascii=False),
            "type_wanted": row.get("type_wanted"),
            "type_hit": row.get("type_hit"),
            "alias_before": row.get("alias_before"),
            "alias_after": row.get("alias_after"),
            "alias_written": bool(row.get("alias_written")),
            "exec_id": row["exec_id"],
            "attempt_id": row.get("attempt_id"),
            "idempotency_key": row["idempotency_key"],
            "fold_rule_version": int(row["fold_rule_version"]),
        }
        self._db.execute(
            """INSERT INTO kb_fold_audit
               (mode, channel, action, hit_layer, raw_name, fold_key, final_entity_id,
                candidates, candidate_count, truncated, source_fact, type_wanted, type_hit,
                alias_before, alias_after, alias_written, exec_id, attempt_id,
                idempotency_key, fold_rule_version)
               VALUES (%(mode)s, %(channel)s, %(action)s, %(hit_layer)s, %(raw_name)s,
                       %(fold_key)s, %(final_entity_id)s, %(candidates)s::jsonb,
                       %(candidate_count)s, %(truncated)s, %(source_fact)s::jsonb,
                       %(type_wanted)s, %(type_hit)s, %(alias_before)s, %(alias_after)s,
                       %(alias_written)s, %(exec_id)s, %(attempt_id)s,
                       %(idempotency_key)s, %(fold_rule_version)s)
               ON CONFLICT (idempotency_key) DO NOTHING""",
            payload,
        )
        logger.debug("[fold] 审计写入 action=%s raw_name=%s channel=%s",
                     row.get("action"), row.get("raw_name"), row.get("channel"))

    def audit_exists(self, idempotency_key: str) -> bool:
        """重试判定：按幂等键查行是否存在（全表恒 committed，无状态列）。"""
        rows = self._db.execute(
            "SELECT 1 FROM kb_fold_audit WHERE idempotency_key = %s LIMIT 1",
            (idempotency_key,),
        )
        return bool(rows)

    def get_audit(self, idempotency_key: str) -> dict | None:
        """取已提交的审计行。重试命中时用它拿回 final_entity_id 与当时的判定。

        type_hit 一并取回：重放审计要记真值，不能在现场重新猜（老行为 type_hit 为空）。
        """
        rows = self._db.execute(
            """SELECT action, final_entity_id, hit_layer, channel, fold_key,
                      alias_written, type_hit
               FROM kb_fold_audit WHERE idempotency_key = %s LIMIT 1""",
            (idempotency_key,),
        )
        return rows[0] if rows else None

    def write_audit_event(self, event_type: str, exec_id: str | None,
                          detail: dict | None = None,
                          related_audit_id: int | None = None) -> None:
        self._db.execute(
            """INSERT INTO kb_fold_audit_event
               (exec_id, event_type, detail, related_audit_id)
               VALUES (%s, %s, %s::jsonb, %s)""",
            (exec_id, event_type, json.dumps(detail or {}, ensure_ascii=False), related_audit_id),
        )

    # ── 挂起队列 ────────────────────────────────────────────────
    def write_unresolved(self, *, bank_id: str, raw_name: str, reason: str,
                         entity_type: str | None = None, fold_key: str | None = None,
                         hit_layer: str | None = None, exec_id: str | None = None,
                         source_fact: dict | None = None,
                         decision_ref: int | None = None) -> None:
        self._db.execute(
            """INSERT INTO kb_fold_unresolved
               (bank_id, entity_type, raw_name, fold_key, reason, hit_layer,
                source_fact, exec_id, decision_ref)
               VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)""",
            (bank_id, entity_type, raw_name, fold_key, reason, hit_layer,
             json.dumps(source_fact or {}, ensure_ascii=False), exec_id, decision_ref),
        )
        logger.debug("[fold] 待处理写入 raw_name=%s reason=%s hit_layer=%s",
                     raw_name, reason, hit_layer)

    def write_deadletter(self, kind: str, payload: dict, note: str = "") -> None:
        self._db.execute(
            """INSERT INTO kb_fold_deadletter (kind, payload, note)
               VALUES (%s, %s::jsonb, %s)""",
            (kind, json.dumps(payload, ensure_ascii=False), note),
        )
        logger.debug("[fold] 死信写入 kind=%s note=%s", kind, note[:80])

    # ── 裁决 ────────────────────────────────────────────────────
    def get_decision(self, bank_id: str, entity_type: str, fold_key: str,
                     version: int) -> dict | None:
        rows = self._db.execute(
            """SELECT id, verdict, approved_entity_id, status
               FROM kb_fold_decision
               WHERE bank_id = %s AND entity_type = %s AND fold_key = %s
                 AND fold_rule_version = %s
               LIMIT 1""",
            (bank_id, entity_type, fold_key, version),
        )
        return rows[0] if rows else None

    # ── shadow 对照 ─────────────────────────────────────────────
    def write_shadow_diff(self, exec_id: str, row: ShadowRow) -> None:
        self._db.execute(
            """INSERT INTO kb_fold_shadow_diff
               (exec_id, turn_id, action_idx, raw_name, entity_type, channel, fold_key,
                current_entity_id, shadow_entity_id, current_action, shadow_action,
                diff_class, strata)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
               ON CONFLICT (exec_id, action_idx, raw_name, entity_type) DO NOTHING""",
            (exec_id, row.turn_id, row.action_idx, row.raw_name, row.entity_type,
             row.channel, row.fold_key, row.current_entity_id, row.shadow_entity_id,
             row.current_action, row.shadow_action, row.diff_class,
             json.dumps(row.strata, ensure_ascii=False)),
        )
        logger.debug("[fold] shadow差异写入 diff_class=%s raw_name=%s",
                     row.diff_class, row.raw_name)

    # ── alias（新表）────────────────────────────────────────────
    def write_alias(self, *, bank_id: str, entity_type: str, alias_name: str,
                    entity_id: str, source: str = "fold") -> bool:
        """幂等 upsert。返回是否真正写入（已存在 / 撞他人一律 False，不抛）。"""
        if not alias_name or alias_name == "":
            return False
        rows = self._db.execute(
            """INSERT INTO kb_entity_alias (bank_id, entity_type, alias_name, entity_id, source)
               VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (bank_id, entity_type, alias_name) DO NOTHING
               RETURNING entity_id""",
            (bank_id, entity_type, alias_name, entity_id, source),
        )
        if rows:
            logger.debug("[fold] 别名写入 %s -> %s", alias_name, entity_id)
        return bool(rows)

    def lookup_alias(self, bank_id: str, entity_type: str, alias_name: str) -> str | None:
        """按 (库, 类型, 别名) 取实体 id。

        加 ORDER BY + JOIN kb_entities：同一别名在同一类型下理论上只有一行
        （主键约束），但历史数据里存在跨类型同名行；没有 ORDER BY 时 LIMIT 1
        由物理行序决定，同一次解析可能换目标。兜底列用 created_at + entity_id，
        因为 kb_entity_alias 没有 id 列。JOIN 顺带挡掉已软删实体。
        """
        rows = self._db.execute(
            """SELECT a.entity_id
               FROM kb_entity_alias a
               JOIN kb_entities e ON e.id = a.entity_id AND e.bank_id = a.bank_id
               WHERE a.bank_id = %s AND a.entity_type = %s AND a.alias_name = %s
                 AND a.invalidated_at IS NULL AND e.deleted_at IS NULL
               ORDER BY a.created_at, a.entity_id
               LIMIT 1""",
            (bank_id, entity_type, alias_name),
        )
        return str(rows[0]["entity_id"]) if rows else None
