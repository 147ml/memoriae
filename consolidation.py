"""Consolidation engine — transforms transient facts into observations via LLM.

Facts arrive in-memory (not from DB). The LLM decides create/update/delete/skip.
On CREATE/UPDATE, entity names are resolved (LLM-chosen candidate first, vector
fallback second), and relations are written to kb_relations.
"""

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone

import psycopg2

try:
    from .llm import chat_text
except ImportError:  # 独立脚本加载（无包上下文）时走平铺导入
    from llm import chat_text

try:
    from .loop import ConsolidationTools, build_tool_schemas, run_loop
except ImportError:  # 同上
    from loop import ConsolidationTools, build_tool_schemas, run_loop

try:
    from .fold import (fold_key as _fold_key_calc, fold_pair, idempotency_key,
                       normalized_type, protected)
    from .fold_store import FoldStore, ShadowRow
except ImportError:  # 同上
    from fold import (fold_key as _fold_key_calc, fold_pair, idempotency_key,
                      normalized_type, protected)
    from fold_store import FoldStore, ShadowRow

logger = logging.getLogger(__name__)

try:
    from .notify import send_alert
except ImportError:  # 以顶层模块方式导入（单测直接 import consolidation）
    from notify import send_alert


class ConsolidationUnsure(Exception):
    """整理拿不准（批级 unsure）：本批一个动作都不执行，turns 保持未处理。

    抛给调用方（batch_process）去告警并保留 turns；连续多次仍拿不准时的兜底
    也在调用方——只有它知道批号和 turns 集合。
    """

    def __init__(self, reasons: list[str]):
        self.reasons = [r for r in reasons if r] or ["（模型没给原因）"]
        super().__init__("；".join(self.reasons)[:500])


def _split_unsure(raw) -> tuple[list[str], list[dict]]:
    """把 LLM 返回的 unsure 拆成「批级」和「单实体类型」两路。

    老写法是 {"name","reason"}：单个实体类型判不出来，写侧只挂起那个实体、
    本批其余照常入库（_handle_unsure），行为不变。
    新写法是批级：模型对整批怎么处置都没把握时，写一条不带 name 的说明
    （字符串或 {"reason"} 对象）。两者共用一个字段，按有没有 name 分流，
    老提示词/老模型的输出（带 name）不会被误判成整批不写。
    """
    batch: list[str] = []
    items: list[dict] = []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return batch, items
    for u in raw:
        if isinstance(u, dict):
            if str(u.get("name") or "").strip():
                items.append(u)
                continue
            reason = str(u.get("reason") or u.get("why") or "").strip()
            batch.append(reason or json.dumps(u, ensure_ascii=False)[:200])
        elif isinstance(u, str) and u.strip():
            batch.append(u.strip())
    return batch, items


_CONSOLIDATE_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "prompts", "consolidate.txt")
_CONSOLIDATE_LOOP_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "prompts",
                                             "consolidate_loop.txt")

# loop 路径的 system 消息：正文提示词（consolidate_loop.txt）走 user 消息，
# 这里只交代身份与「必须交卷」。
_LOOP_SYSTEM_PROMPT = ("你是知识归纳引擎。可以先用工具核对知识库里的实体、类型和已有记忆，"
                       "核对完成后调用 submit_actions 提交最终动作。")

# since 字段允许的日期格式。LLM 按抽取规则 7 只保证「带日期的绝对描述」，
# 实际可能给 2026-11、2026 甚至中文月份——解析不了就落 NULL，不能让整批失败。
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y-%m", "%Y/%m", "%Y")


def _deduplicate_by_id(rows: list[dict]) -> list[dict]:
    """Deduplicate a list of dicts by 'id' field, preserving order."""
    seen = set()
    result = []
    for row in rows:
        if row["id"] not in seen:
            seen.add(row["id"])
            result.append(row)
    return result


# 实体新建的唯一出口。两条解析链（legacy / new）都必须走它，否则并发窗口里
# 后到的一方会被 uniq_entities_bank_lower_name 打挂整批。
_ENTITY_INSERT_SQL = """INSERT INTO kb_entities (bank_id, name, entity_type, embedding, updated_at)
               VALUES ('default', %s, %s, %s::vector, NOW()) RETURNING id"""

# 撞唯一索引后的重查：索引按 lower(name) 建，所以这里也按大小写不敏感找
# （对方可能用不同大小写插进来）；只认存活行，软删的墓碑不是可复用目标。
_ENTITY_SAME_NAME_SQL = """SELECT id, entity_type FROM kb_entities
               WHERE bank_id = 'default' AND lower(name) = lower(%s) AND deleted_at IS NULL
               ORDER BY id LIMIT 1"""


def _insert_entity_guarded(db, name: str, entity_type: str, embedding) -> list[dict]:
    """新建实体；撞「同名唯一」索引时把 UniqueViolation 原样抛给调用方。

    为什么需要这层：实体按名字唯一（``uniq_entities_bank_lower_name``），两批
    并发解析同一个新名字时双方都查不到、都 INSERT，后到的必然撞索引。异常直接
    冒出去会让整批 20 轮被标成失败重试；实际只需改回「复用对方刚建的那行」。
    这里只保证冲突之后连接仍然可用：

      * 事务内 → 包 savepoint，冲突只退这一条，外层事务不会变成 aborted
      * 自动提交 → 单条 INSERT 自成事务，服务端已回滚，连接可直接再用

    重查与缓存/审计的写法两条链不同，由调用方自己 catch 后处理。
    """
    params = (name, entity_type, embedding)
    if not getattr(db, "in_transaction", False):
        return db.execute(_ENTITY_INSERT_SQL, params)
    with db.savepoint("uniq_entity_name"):
        return db.execute(_ENTITY_INSERT_SQL, params)


def _find_live_entity_by_name_ci(db, name: str):
    """按名字大小写不敏感地找一条未软删实体；撞索引后用它复用对方建的行。"""
    rows = db.execute(_ENTITY_SAME_NAME_SQL, (name,))
    return rows[0] if rows else None


class _FoldContext:
    """一批的归化上下文（模式 / 版本 / 运行身份 / 批内缓存）。

    shadow 期的旁路结果先攒在 experiments 里、批末一次性落 kb_fold_shadow_diff，
    绝不逐条写库；active 期直接写审计。
    """

    __slots__ = ("mode", "version", "exec_id", "store", "entity_by_key",
                 "entity_type_by_key", "experiments", "action_idx")

    def __init__(self, mode: str, version: int, exec_id: str, store):
        self.mode = mode
        self.version = version
        self.exec_id = exec_id
        self.store = store
        # 实体槽缓存：键必须是 (名字, 类型)。同批同名但类型不同是两个实体，
        # 用裸名字做键会把 tool 和 project 并成一个（对照测试实测过）。
        self.entity_by_key: dict[tuple[str, str], str] = {}
        # 缓存命中时的「库里实际类型」：审计的 type_hit 必须记真值，
        # 而缓存只存了 id；同名跨类型复用后 etype ≠ lib_type，不能拿 etype 充数。
        self.entity_type_by_key: dict[tuple[str, str], str] = {}
        self.experiments = []
        self.action_idx = 0


class ConsolidationEngine:
    """Processes facts → creates/updates/deletes observations via LLM."""

    def __init__(self, db, embedding, llm_spec, llm_model: str, config):
        self._db = db
        self._embedding = embedding
        self._llm_spec = llm_spec
        self._model = llm_model
        self._config = config
        self._prompt = open(_CONSOLIDATE_PROMPT_PATH, encoding="utf-8").read()
        # loop 提示词缺失时退化为单次调用（部署漏文件不至于把整理整挂）
        self._loop_prompt = ""
        try:
            self._loop_prompt = open(_CONSOLIDATE_LOOP_PROMPT_PATH,
                                     encoding="utf-8").read()
        except OSError:
            logger.warning("整理 loop 提示词缺失（%s），整理走单次调用",
                           _CONSOLIDATE_LOOP_PROMPT_PATH)
        # 实体归化上下文：每批一次（run() 里 _fold_enter / finally _fold_exit）。
        # 未启用（无 kb_fold_config 表或 mode=off）时保持 None —— 解析直接走
        # _resolve_entity_legacy，行为与改造前逐字节一致。
        self._fold_ctx = None

    # ── main entry point ────────────────────────────────────────────

    def run(self, facts: list[dict]) -> int:
        """Process a list of facts. Returns number of actions executed."""
        import time as _time
        t0 = _time.monotonic()

        if not facts:
            return 0

        # Find candidate observations for each fact
        all_candidates = []
        for f in facts:
            emb = f.get("embedding")
            if emb:
                candidates = self._find_candidate_observations(emb)
                all_candidates.extend(candidates)
        unique_obs = _deduplicate_by_id(all_candidates)

        # 候选实体（用 fact 已算好的向量召回，零额外 API 调用）
        fact_candidates = self._collect_fact_candidates(facts)

        # LLM decides
        actions = self._llm_consolidate(facts, unique_obs, fact_candidates)

        # 批级 unsure：整批不写。判断必须放在 _fold_enter / _execute_actions 之前，
        # 才能保证「一个 action 都不执行」（库零写入）。这里只抛，告警和 turns
        # 的处置交给调用方——批号与重试次数只有 batch_process 知道。
        if isinstance(actions, dict):
            batch_unsure, entity_unsure = _split_unsure(actions.get("unsure"))
            # 单实体类型拿不准仍走老路：写阶段只挂起该实体，本批其余照常
            actions["_unsure"] = entity_unsure
        else:
            batch_unsure = []
        if batch_unsure:
            logger.warning("整理拿不准，整批不写入：%s", "；".join(batch_unsure)[:500])
            raise ConsolidationUnsure(batch_unsure)

        # Execute（归化上下文只覆盖写阶段：LLM/embedding 都已在前面算完）
        self._fold_enter()
        try:
            count = self._execute_actions(actions, facts, unique_obs)
        finally:
            self._fold_exit()

        from collections import Counter
        type_counts = Counter(a.get("type", "") for a in actions.get("actions", []))
        logger.info(
            "[consolidate] 完成 事实=%d 候选观察=%d 动作=%d个 分布=%s 耗时=%.1fs",
            len(facts), len(unique_obs), count, dict(type_counts),
            _time.monotonic() - t0,
        )
        return count

    # ── private helpers ─────────────────────────────────────────────

    def _find_candidate_observations(self, fact_embedding):
        """Find top-10 most similar observations for a fact embedding."""
        return self._db.execute(
            """SELECT id, content, evidence, proof_count, entity_ids
               FROM kb_observations
               WHERE embedding IS NOT NULL
               ORDER BY embedding <=> %s::vector LIMIT 10""",
            (fact_embedding,),
        )

    def _candidate_descriptions(self, ids: list[str]) -> dict[str, str]:
        """候选实体各取最近一条观察的摘要（≤80 字）。

        只给名字时模型没法判同名候选是不是同一个东西（SPD 保护器 vs SPD 标准），
        给一句内容摘要它才能按事实判，而不是按字面判。
        """
        if not ids:
            return {}
        try:
            rows = self._db.execute(
                """SELECT DISTINCT ON (eid) eid::text AS eid, left(content, 80) AS snippet
                   FROM kb_observations, unnest(entity_ids) AS eid
                   WHERE entity_ids && %s::uuid[]
                   ORDER BY eid, created_at DESC""",
                (ids,),
            )
            return {r["eid"]: (r["snippet"] or "").strip() for r in rows}
        except Exception:
            logger.exception("候选实体摘要查询失败，候选按纯名字给出")
            return {}

    def _existing_types(self) -> list[str]:
        """库里现有的实体类型（按出现次数排），塞给模型当复用参考。

        词表从数据里长出来，不靠人预设；other 是历史兜底值，不再往下传。
        """
        try:
            rows = self._db.execute(
                """SELECT entity_type, count(*) AS n FROM kb_entities
                   WHERE bank_id = 'default' AND deleted_at IS NULL
                     AND entity_type IS NOT NULL AND entity_type <> '' AND entity_type <> 'other'
                   GROUP BY 1 ORDER BY n DESC LIMIT 20"""
            )
            return [r["entity_type"] for r in rows]
        except Exception:
            return []

    def _conflict_names(self) -> set[str]:
        """历史上被判过「同名但指不同东西」的实体名，用于候选提示。"""
        try:
            rows = self._db.execute(
                """SELECT DISTINCT raw_name FROM kb_fold_unresolved
                   WHERE bank_id = 'default' AND status = 'open' AND hit_layer = 'same_name'"""
            )
            return {r["raw_name"] for r in rows}
        except Exception:
            return set()

    def _mark_same_name_conflict(self, raw: str, etype: str) -> None:
        """记一条「同名却判了新实体」的信号，供以后候选提示。

        只做提示、不做硬规则：同名命中但模型判 new，可能是真多义，也可能是模型
        偷懒。记下来让下一次判断多一个参照，判错了可以按 status 撤掉。
        同名只留一条 open 记录，不重复写。
        """
        try:
            dup = self._db.execute(
                """SELECT 1 FROM kb_fold_unresolved
                   WHERE bank_id = 'default' AND raw_name = %s AND status = 'open'
                     AND hit_layer = 'same_name' LIMIT 1""",
                (raw,),
            )
            if dup:
                return
            self._db.execute(
                """INSERT INTO kb_fold_unresolved
                   (bank_id, entity_type, raw_name, reason, hit_layer, status)
                   VALUES ('default', %s, %s, 'other', 'same_name', 'open')""",
                (etype, raw),
            )
        except Exception:
            logger.exception("写同名冲突标记失败（不影响主流程）")

    def _collect_fact_candidates(self, facts: list[dict]) -> dict[int, list[dict]]:
        """每条 fact 用它自己的向量召回相近的已有实体，作为 LLM 消歧的候选。

        返回 {fact 序号(1-based): [{"id","name","distance","desc","conflict"}, ...]}。
        这是唯一能在「LLM 调用之前」拿到候选的途径——fact 向量在 batch_process
        里已经算好，不额外调 API。召回不到就不给候选，LLM 会判 new。

        每个候选除了名字和距离，还带 desc（最近一条观察的摘要）和 conflict
        （该名字历史上有过同名不同义的判定）。
        """
        threshold = getattr(self._config, "entity_candidate_distance", 0.30)
        topk = getattr(self._config, "entity_candidate_topk", 5)
        conflicts = self._conflict_names()
        out: dict[int, list[dict]] = {}
        for i, f in enumerate(facts, 1):
            emb = f.get("embedding")
            if not emb:
                continue
            try:
                rows = self._db.execute(
                    """SELECT id, name, entity_type, (embedding <=> %s::vector) AS distance
                       FROM kb_entities
                       WHERE bank_id = 'default' AND embedding IS NOT NULL
                         AND deleted_at IS NULL
                         AND embedding <=> %s::vector < %s
                       ORDER BY distance LIMIT %s""",
                    (emb, emb, threshold, topk),
                )
                if rows:
                    descs = self._candidate_descriptions([str(r["id"]) for r in rows])
                    out[i] = [
                        dict(r, desc=descs.get(str(r["id"]), ""),
                             conflict=r["name"] in conflicts)
                        for r in rows
                    ]
            except Exception:
                logger.exception("候选实体召回失败，本条跳过（不影响主流程）")
        return out

    def _consolidate_texts(
        self,
        facts: list[dict],
        observations: list[dict],
        fact_candidates: dict[int, list[dict]],
    ) -> dict[str, str]:
        """拼提示词变量：facts / observations / 候选实体 / 现有类型。

        单次调用与 loop 两条路径共用这一份格式化，不各写一遍。
        """
        def fmt_cand(c: dict) -> str:
            """候选项的统一文本：名字[类型](id=xxx)「最近观察摘要」⚠同名冲突。"""
            typ = (c.get("entity_type") or "").strip()
            s = f"{c['name']}[{typ or '未标'}]" if typ else f"{c['name']}"
            s += f"(id={c['id']})"
            d = (c.get("desc") or "").replace("\n", " ").strip()
            if d:
                s += f"「{d}」"
            if c.get("conflict"):
                s += " ⚠同名冲突"
            return s

        # Format facts: 序号 + 来源 + 原文 + 四个结构槽 + 该条的候选实体
        facts_lines = []
        for i, f in enumerate(facts, 1):
            parts = [f"#{i} [{f.get('f', 'user')}] {f['t']}"]
            slots = []
            for key, label in (("subject", "主体"), ("predicate", "关系"),
                               ("object", "客体"), ("since", "起效")):
                v = (f.get(key) or "").strip()
                if v:
                    slots.append(f"{label}={v}")
            if slots:
                parts.append("｜ " + " ".join(slots))
            cands = fact_candidates.get(i) or []
            if cands:
                ctext = "; ".join(fmt_cand(c) for c in cands)
                parts.append(f"｜ 候选实体: {ctext}")
            facts_lines.append(" ".join(parts))
        facts_text = "\n".join(facts_lines)

        obs_text = "\n".join(
            f"id={o['id']} content={o['content']} "
            f"evidence_count={len(o.get('evidence', []) or [])}"
            f" entity_ids={o.get('entity_ids', 'none')}"
            for o in observations
        )

        # 候选实体清单（对应提示词里的 {candidate_entities}）
        cand_lines = []
        for i in sorted(fact_candidates):
            for c in fact_candidates[i]:
                cand_lines.append(f"  - 第{i}条事实: {fmt_cand(c)}")
        candidates_text = "\n".join(cand_lines) if cand_lines else "（无）"

        return {
            "facts_text": facts_text,
            "obs_text": obs_text,
            "candidates_text": candidates_text,
            "types_text": "、".join(self._existing_types()) or "（暂无）",
        }

    def _render_consolidate_prompt(self, template: str, texts: dict[str, str]) -> str:
        """把共用文本灌进提示词模板。"""
        return (
            template
            .replace("{new_facts_with_index}", texts["facts_text"])
            .replace("{existing_observations_with_index}", texts["obs_text"])
            .replace("{candidate_entities}", texts["candidates_text"])
            .replace("{existing_types}", texts["types_text"])
        )

    def _llm_consolidate_loop(self, texts: dict[str, str]) -> dict:
        """走多轮工具循环：模型自己调 submit_actions 交卷。

        返回 {"actions": [...], "unsure": [...]}；异常一律由调用方兜住回退。
        """
        prompt = self._render_consolidate_prompt(
            getattr(self, "_loop_prompt", "") or self._prompt, texts)
        worker = ConsolidationTools(self._db, self._embedding)
        return run_loop(
            self._llm_spec, self._model,
            system_prompt=_LOOP_SYSTEM_PROMPT,
            user_prompt=prompt,
            tools=build_tool_schemas(),
            executor=worker.dispatch,
            max_rounds=int(getattr(self._config, "consolidate_loop_max_rounds", 30)),
            max_tokens=393216,
            reasoning_effort=getattr(self._config, "reasoning_effort", "high"),
        )

    def _llm_consolidate(
        self,
        facts: list[dict],
        observations: list[dict],
        fact_candidates: dict[int, list[dict]] | None = None,
    ) -> dict:
        """Call LLM to decide create/update/delete/skip for each fact.

        优先走多轮工具循环（模型可以先查库核对再交卷）；loop 任何异常都回退
        单次调用。单次路径是兜底，逻辑保持原样。
        """
        import time as _time

        fact_candidates = fact_candidates or {}
        texts = self._consolidate_texts(facts, observations, fact_candidates)

        if (getattr(self._config, "consolidate_loop_enabled", False)
                and getattr(self, "_loop_prompt", "")):
            try:
                data = self._llm_consolidate_loop(texts)
            except Exception as e:      # 任何异常都不许打断整理：回退单次
                logger.warning("整理 loop 失败，回退单次调用: %s", e)
            else:
                if isinstance(data, dict):
                    data["_unsure"] = data.get("unsure") or []
                    return data
                logger.warning("整理 loop 返回的不是对象（%s），回退单次调用",
                               type(data).__name__)

        prompt = self._render_consolidate_prompt(self._prompt, texts)

        for attempt in range(2):
            try:
                raw = chat_text(
                    self._llm_spec, self._model,
                    [{"role": "user", "content": prompt}],
                    max_tokens=393216,
                    reasoning_effort=getattr(self._config, "reasoning_effort", "high"),
                )
                if not raw or not raw.strip():
                    raise ValueError("empty LLM response")
                raw = raw.strip()
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                    raw = raw.strip()
                data = json.loads(raw)
                if isinstance(data, dict):
                    data["_unsure"] = data.get("unsure") or []
                return data
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                if attempt < 1:
                    _time.sleep(2.0)
                    continue
                # 抛而不是返回空 actions：空 actions 会让调用方把本批当「无事可做」
                # 标 processed，整批事实被静默丢弃。抛出去才会走 batch_process 的
                # consolidation_ok=False → turns 留待重试。
                logger.error(f"LLM consolidation failed after 2 attempts: {e}")
                raise

    def _execute_actions(self, actions: dict, facts: list[dict], observations: list[dict]) -> int:
        """Execute LLM-decided actions. Returns count of non-skip actions."""
        # 批内实体名 → 向量：一次批量 embed，替代逐个 embed_one
        name_emb_cache = self._embed_entity_names(actions)
        name_to_id: dict[str, str] = {}

        # 类型拿不准的实体：不建、不关联，但同一批其他部分照常写。
        unsure = [u for u in (actions.get("_unsure") or []) if isinstance(u, dict)]
        self._unsure_names = {
            str(u.get("name") or "").strip() for u in unsure
            if str(u.get("name") or "").strip()
        }
        self._unsure_items = unsure

        count = 0
        _actions_list = actions.get("actions", [])
        _total = len(_actions_list)
        import time as _time
        for _idx, action in enumerate(_actions_list, 1):
            atype = action.get("type", "")
            _t_act = _time.monotonic()
            try:
                if atype == "create":
                    self._execute_create(action, facts, name_emb_cache, name_to_id)
                    count += 1
                elif atype == "update":
                    oid = self._resolve_observation_id(
                        action.get("observation_id", ""), observations
                    )
                    if not oid:
                        continue
                    self._execute_update(oid, action, facts, name_emb_cache, name_to_id)
                    count += 1
                elif atype == "delete":
                    oid = self._resolve_observation_id(
                        action.get("observation_id", ""), observations
                    )
                    if not oid:
                        continue
                    self._execute_delete(oid)
                    count += 1
            except Exception:
                logger.exception(f"Consolidation action failed: {action}")
            finally:
                logger.debug("[consolidate] 动作 %d/%d type=%s 耗时=%.2fs",
                             _idx, _total, atype, _time.monotonic() - _t_act)

        if unsure:
            self._handle_unsure(unsure, facts)

        self._unsure_names = set()
        self._unsure_items = []
        return count

    # ── 类型拿不准：挂起 + 通知 ─────────────────────────────────

    def _handle_unsure(self, unsure: list[dict], facts: list[dict]) -> None:
        """把「类型判不出来」的实体挂起：入库记录 + 通知人 + 之后批次暂停。

        本批其他部分已经正常写完，这里只做三件事：
        1. 每个拿不准的实体在 kb_fold_unresolved 留一条 open 记录（待处理队列）
        2. 把情况发到 alert_cmd，内容由代码拼（实体名 + 模型给的理由 + 相关事实原文）
        3. 之后的批次看到 open 记录就跳过，直到人工处理
        """
        lines = []
        for u in unsure:
            nm = str(u.get("name") or "").strip()
            reason = str(u.get("reason") or "").strip()
            if not nm:
                continue
            try:
                self._db.execute(
                    """INSERT INTO kb_fold_unresolved
                       (bank_id, raw_name, reason, hit_layer, source_fact, status)
                       VALUES ('default', %s, 'other', 'type_unsure', %s::jsonb, 'open')""",
                    (nm, json.dumps({"reason": reason}, ensure_ascii=False)),
                )
            except Exception:
                logger.exception("写类型待处理记录失败")
            detail = f"· {nm}：{reason}" if reason else f"· {nm}：（模型没说理由）"
            lines.append(detail)

        if not lines:
            return

        body = (
            "白泽有实体类型待定\n\n"
            + "\n".join(lines[:10])
            + ("\n…（还有 %d 条）" % (len(lines) - 10) if len(lines) > 10 else "")
        )
        logger.warning("类型拿不准，后续批次暂停：%s", body.replace("\n", " "))
        self._notify_alert(body)

    def _notify_alert(self, text: str) -> None:
        """把需要人处理的消息发到 alert_cmd（未配置只记日志），不影响入库主流程。"""
        send_alert(text, getattr(self._config, "alert_cmd", ""))

    def _embed_entity_names(self, actions: dict) -> dict[str, list[float]]:
        """收集本批所有实体名，一次批量 embed。失败返回空 dict（回退逐个 embed）。"""
        names = set()
        for a in actions.get("actions", []) or []:
            for e in (a.get("entities") or []):
                if isinstance(e, dict):
                    n = (e.get("name") or "").strip()
                    if n:
                        names.add(n)
            for r in (a.get("relations") or []):
                if not isinstance(r, dict):
                    continue
                for key in ("subject", "object"):
                    n = (r.get(key) or "").strip()
                    if n:
                        names.add(n)
                        # 端点可能写成 "A 和 B"，_split_endpoints 会拆开逐段匹配；
                        # 拆出来的段也必须预先算好向量，否则新建实体时 miss →
                        # 抛 transient 整批重试（本可以一次算完）。
                        for part in re.split(r"[、,，;；/]|和|与|及", n):
                            part = part.strip()
                            if part:
                                names.add(part)
        if not names:
            return {}
        ordered = sorted(names)
        try:
            vecs = self._embedding.embed(ordered)
            return {n: v for n, v in zip(ordered, vecs)}
        except Exception:
            logger.exception("批量 embed 实体名失败，回退逐个 embed")
            return {}

    def _resolve_observation_id(self, oid: str, observations: list[dict]) -> str:
        """Map numeric-index IDs to actual UUID from observations, as safety net.

        LLM 偶发输出残缺 UUID（少字符，如首段 7 位）→ 直接当 uuid 查库会抛
        invalid input syntax 导致整条动作失败。这里先做格式校验；残缺时按首段前缀在现有
        observations 里找唯一命中并修复，修不了就返回空串让调用方跳过该动作。
        """
        if not oid:
            return oid
        oid = str(oid).strip()
        # 1) 数字索引 → 第 N 条观察
        try:
            idx = int(oid)
            if observations and 1 <= idx <= len(observations):
                return observations[idx - 1]["id"]
            return oid
        except (ValueError, IndexError):
            pass
        # 2) 合法 UUID 直接通过
        try:
            uuid.UUID(oid)
            return oid
        except (ValueError, AttributeError):
            pass
        # 3) 残缺 UUID → 首段前缀唯一匹配修复
        prefix = oid.split("-")[0].lower()
        if len(prefix) >= 6 and observations:
            hits = [o["id"] for o in observations
                    if str(o["id"]).lower().startswith(prefix)]
            if len(hits) == 1:
                logger.warning(f"修复残缺 observation_id: {oid!r} -> {hits[0]}")
                return str(hits[0])
            logger.warning(f"无法修复 observation_id {oid!r}（前缀命中 {len(hits)} 条）——跳过该动作")
            return ""
        logger.warning(f"非法 observation_id {oid!r}——跳过该动作")
        return ""

    # ── action executors ────────────────────────────────────────────

    def _execute_create(
        self,
        action: dict,
        facts: list[dict],
        name_emb_cache: dict[str, list[float]],
        name_to_id: dict[str, str],
    ) -> None:
        text = action.get("text", "")
        source_fact_ids = action.get("source_fact_ids", [])
        if not source_fact_ids:
            logger.warning("CREATE with empty source_fact_ids — skipping")
            return

        # Collect evidence quotes from source facts
        fact_map = {i + 1: f for i, f in enumerate(facts)}
        evidence = []
        for fid in source_fact_ids:
            fact = fact_map.get(fid)
            if fact:
                evidence.append({
                    "quote": fact["t"],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                })

        embedding = self._embedding.embed_one(text)

        # Resolve entities（LLM 候选优先 → 向量兜底 → 新建）
        # 关系端点也一并解析：模型偶尔只把 subject 列进 entities、漏掉 object，
        # 不补齐就会因为端点找不到而丢整条边。
        wanted: list[tuple[str, str, str]] = []
        seen_names: set[str] = set()
        for ent in (action.get("entities") or []):
            if not isinstance(ent, dict):
                continue
            nm = (ent.get("name") or "").strip()
            if nm and nm not in seen_names:
                seen_names.add(nm)
                wanted.append((nm, ent.get("type", "other"), ent.get("use_id", "")))
        for r in (action.get("relations") or []):
            if not isinstance(r, dict):
                continue
            for key in ("subject", "object"):
                nm = (r.get(key) or "").strip()
                if nm and nm not in seen_names:
                    seen_names.add(nm)
                    wanted.append((nm, "other", ""))

        entity_ids = []
        for nm, etype, use_id in wanted:
            if nm in getattr(self, "_unsure_names", set()):
                continue  # 类型拿不准：实体位空着，等人工处理
            eid = self._resolve_entity(nm, etype, use_id, name_emb_cache, name_to_id)
            if eid and eid not in entity_ids:
                entity_ids.append(eid)

        self._db.execute(
            """INSERT INTO kb_observations
               (bank_id, content, evidence, proof_count, freshness, embedding, entity_ids)
               VALUES (%s, %s, %s::jsonb, %s, 'new', %s::vector, %s::uuid[])""",
            ("default", text, json.dumps(evidence), len(source_fact_ids), embedding, entity_ids),
        )

        # 关系落库（边写失败不影响上面已写入的 observation）
        self._write_relations(action, name_to_id)

    def _execute_update(
        self,
        observation_id: str,
        action: dict,
        facts: list[dict],
        name_emb_cache: dict[str, list[float]],
        name_to_id: dict[str, str],
    ) -> None:
        rows = self._db.execute(
            "SELECT content, evidence, entity_ids FROM kb_observations WHERE id = %s",
            (observation_id,),
        )
        if not rows:
            logger.warning(f"Observation {observation_id} not found for update")
            return
        obs = rows[0]
        existing = obs["evidence"] or []
        source_fact_ids = action.get("source_fact_ids", [])

        fact_map = {i + 1: f for i, f in enumerate(facts)}
        new_evidence = []
        for fid in source_fact_ids:
            fact = fact_map.get(fid)
            if fact:
                new_evidence.append({
                    "quote": fact["t"],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                })

        text = action.get("text", "")
        merged = (existing + new_evidence)[-self._config.consolidation_max_evidence:]
        embedding = self._embedding.embed_one(text)

        # Keep existing entity_ids; add any new ones from the action if present
        raw_eids = obs.get("entity_ids") or []
        if isinstance(raw_eids, str):
            # PostgreSQL UUID[] comes back as '{uuid1,uuid2}' — parse it
            cleaned = raw_eids.strip("{}")
            existing_eids = [u.strip() for u in cleaned.split(",") if u.strip()]
        else:
            existing_eids = list(raw_eids)
        # 实体 + 关系端点都解析（补模型偶尔漏列的端点）
        wanted: list[tuple[str, str, str]] = []
        seen_names: set[str] = set()
        for ent in (action.get("entities") or []):
            if not isinstance(ent, dict):
                continue
            nm = (ent.get("name") or "").strip()
            if nm and nm not in seen_names:
                seen_names.add(nm)
                wanted.append((nm, ent.get("type", "other"), ent.get("use_id", "")))
        for r in (action.get("relations") or []):
            if not isinstance(r, dict):
                continue
            for key in ("subject", "object"):
                nm = (r.get(key) or "").strip()
                if nm and nm not in seen_names:
                    seen_names.add(nm)
                    wanted.append((nm, "other", ""))

        for nm, etype, use_id in wanted:
            if nm in getattr(self, "_unsure_names", set()):
                continue  # 类型拿不准：实体位空着，等人工处理
            eid = self._resolve_entity(nm, etype, use_id, name_emb_cache, name_to_id)
            if eid and eid not in existing_eids:
                existing_eids.append(eid)

        history_entry = json.dumps([{
            "previous_content": obs["content"],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }])
        self._db.execute(
            """UPDATE kb_observations
               SET content = %s, evidence = %s::jsonb, proof_count = %s,
                   embedding = %s::vector,
                   evolution = COALESCE(evolution, '[]'::jsonb) || %s::jsonb,
                   entity_ids = %s::uuid[],
                   updated_at = NOW()
               WHERE id = %s""",
            (
                text, json.dumps(merged), len(merged), embedding,
                history_entry, existing_eids, observation_id,
            ),
        )

        # UPDATE 也写边——常态路径是 UPDATE，不是 CREATE
        self._write_relations(action, name_to_id)

    def _execute_delete(self, observation_id: str) -> None:
        if not observation_id:
            return
        # 检查是否存在再删除
        before = self._db.execute(
            "SELECT COUNT(*) AS cnt FROM kb_observations WHERE id = %s",
            (observation_id,),
        )
        if not before or before[0]["cnt"] == 0:
            logger.warning(f"DELETE 跳过：observation {observation_id} 不存在")
            return
        self._db.execute("DELETE FROM kb_observations WHERE id = %s", (observation_id,))
        logger.info(f"DELETE: observation {observation_id} 已删除")

    # ── relations ───────────────────────────────────────────────────

    def _write_relations(self, action: dict, name_to_id: dict[str, str]) -> int:
        """把 action.relations 写进 kb_relations。

        - 端点只用本批已解析出的实体（name_to_id），解析不到的边直接跳过，
          不调实体解析，避免造出孤立实体。
        - 自环跳过；predicate 截断 50 字符；同三元组重复由唯一约束挡掉。
        - 每条边独立 try，一条失败不影响其它边、也不影响已写入的 observation。
        """
        rels = action.get("relations") or []
        if not isinstance(rels, list):
            return 0

        written = 0
        for r in rels:
            if not isinstance(r, dict):
                continue
            s = (r.get("subject") or "").strip()
            o = (r.get("object") or "").strip()
            p = (r.get("predicate") or "").strip()[:50]
            if not s or not o or not p:
                continue
            sids = self._split_endpoints(s, name_to_id)
            tids = self._split_endpoints(o, name_to_id)
            if not sids or not tids:
                logger.debug(f"关系端点未解析，跳过: {s} -{p}-> {o}")
                continue
            valid_from = self._parse_date(r.get("since"))
            for sid in sids:
                for tid in tids:
                    if sid == tid:
                        continue
                    try:
                        self._db.execute(
                            """INSERT INTO kb_relations
                               (bank_id, source_id, target_id, relation_type, metadata, valid_from)
                               VALUES ('default', %s, %s, %s, %s::jsonb, %s)
                               ON CONFLICT (source_id, target_id, relation_type) DO NOTHING""",
                            (
                                sid, tid, p,
                                json.dumps({"recorded_at": datetime.now(timezone.utc).isoformat()}),
                                valid_from,
                            ),
                        )
                        written += 1
                    except Exception:
                        logger.exception(f"写关系失败（跳过该边）: {s} -{p}-> {o}")
        return written

    @staticmethod
    def _split_endpoints(raw: str, name_to_id: dict[str, str]) -> list[str]:
        """端点名可能写成一串（"A 和 B"），拆开逐个匹配已有实体。

        先精确匹配；匹配不到再按常见连接词切分。切出来的片段仍要求精确命中，
        不做子串模糊匹配——避免 "用户" 误扩到 "用户偏好"。
        """
        raw = (raw or "").strip()
        if not raw:
            return []
        if raw in name_to_id:
            return [name_to_id[raw]]
        ids = []
        for part in re.split(r"[、,，;；/]|和|与|及", raw):
            part = part.strip()
            if part and part in name_to_id:
                ids.append(name_to_id[part])
        # 去重保序
        return list(dict.fromkeys(ids))

    @staticmethod
    def _parse_date(raw) -> datetime | None:
        """since → TIMESTAMPTZ。解析不了返回 None（列可空），绝不抛异常。"""
        if raw is None:
            return None
        s = str(raw).strip()
        if not s:
            return None
        # 去掉可能带的时间部分
        s = s.split("T")[0].split(" ")[0]
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        logger.debug(f"since 无法解析，落 NULL: {raw!r}")
        return None

    # ── entity resolution ───────────────────────────────────────────

    def _resolve_entity_legacy(
        self,
        name: str,
        entity_type: str,
        use_id: str,
        name_emb_cache: dict[str, list[float]],
        name_to_id: dict[str, str],
    ) -> str:
        """【基线副本，勿改】改造前的实体消歧实现。

        shadow 期的业务链就是它——「shadow 不改变业务行为」全靠这段不变。
        内部只调 *_legacy helper、只读旧表和旧列，不依赖任何新链路。
        要改行为请去 _resolve_entity_new，这里一个字都不要动。

        实体消歧：LLM 指定的候选 id 优先 → 同名兜底 → 新建。

        use_id 来自 consolidate 提示词的候选实体段。LLM 没给、给错、或 id
        不存在时一律回退原有逻辑，绝不因为消歧失败而丢实体。
        """
        name = (name or "").strip()
        if not name:
            return ""
        if name in name_to_id:
            return name_to_id[name]

        # 1) LLM 明确指定复用已有实体
        use_id = str(use_id or "").strip()
        if use_id and use_id.lower() != "new":
            try:
                rows = self._db.execute(
                    "SELECT id, name FROM kb_entities "
                    "WHERE id::text = %s AND bank_id = 'default' AND deleted_at IS NULL",
                    (use_id,),
                )
                if rows:
                    eid = str(rows[0]["id"])
                    if rows[0]["name"] != name:
                        self._record_alias_legacy(eid, name)
                    name_to_id[name] = eid
                    return eid
                logger.warning(f"LLM 给的 use_id 不存在，回退新建: {use_id!r}")
            except Exception:
                logger.exception(f"按 use_id 查实体失败，回退: {use_id!r}")

        # 2) 同名兜底（绝对安全：名字完全一致就是同一个实体）
        #    不用向量近邻兜底——实测 "AlphaZZ" 与 "BetaZZ" 这种只差首字母的名字
        #    余弦距离 < 0.1，会被误判成同一个实体，把两个节点合成一个、关系变成自环。
        try:
            rows = self._db.execute(
                """SELECT id, name FROM kb_entities
                   WHERE bank_id = 'default' AND name = %s
                     AND deleted_at IS NULL LIMIT 1""",
                (name,),
            )
            if rows:
                eid = str(rows[0]["id"])
                name_to_id[name] = eid
                return eid
        except Exception:
            logger.exception("同名查实体失败，回退新建")

        # 3) 新建
        #    并发保护（本函数唯一的后加改动）：第 2 步同名兜底查过没有，但另一批
        #    可能在这之后插了同名行 —— uniq_entities_bank_lower_name 会挡住本条
        #    INSERT。撞了就重查并复用对方那行；重查也找不到（对方刚软删，极小窗口）
        #    才把原异常抛出去，绝不静默返回空 id。
        emb = name_emb_cache.get(name)
        if not emb:
            emb = self._embedding.embed_one(name)
        try:
            rows = _insert_entity_guarded(self._db, name, entity_type, emb)
        except psycopg2.errors.UniqueViolation:
            hit = _find_live_entity_by_name_ci(self._db, name)
            if hit is None:
                raise
            eid = str(hit["id"])
            name_to_id[name] = eid
            logger.warning("新建实体 %r 撞同名唯一索引，复用并发建出的实体 %s", name, eid)
            return eid
        eid = str(rows[0]["id"]) if rows else ""
        if eid:
            name_to_id[name] = eid
        return eid

    def _record_alias_legacy(self, entity_id: str, alias: str) -> None:
        """【基线副本，勿改】把 alias 追加进 kb_entities.aliases 数组。

        新链不再写这个数组（改用 kb_entity_alias 表），但 legacy 路径必须保持
        原样——否则 shadow 基线就变了。
        """
        try:
            self._db.execute(
                """UPDATE kb_entities
                   SET aliases = array_append(COALESCE(aliases, ARRAY[]::text[]), %s),
                       updated_at = NOW()
                   WHERE id = %s AND NOT (%s = ANY(COALESCE(aliases, ARRAY[]::text[])))""",
                (alias, entity_id, alias),
            )
        except Exception:
            pass  # best-effort

    # ── 实体归化：上下文与分流 ─────────────────────────────────────

    _ACTION_REUSED = "reused"
    _ACTION_CREATED = "create_new"
    _ACTION_UNRESOLVED = "unresolved"
    _ACTION_SKIP = "skip"

    def _fold_enter(self) -> None:
        """每批开始时读开关并建立上下文。

        任何异常（表不存在、迁移没跑、连接抖动）都降级为「未启用」——
        归化是增强功能，绝不能因为它没准备好就打断入库。
        """
        self._fold_ctx = None
        try:
            store = FoldStore(self._db)
            cfg = store.get_config("default")
            if cfg.mode == "off":
                return
            if not self._fold_migration_ready():
                logger.error("归化已开启但迁移未完成（kb_entities 缺 deleted_at/merged_into），"
                             "本批降级为未启用")
                return
            self._fold_ctx = _FoldContext(
                mode=cfg.mode,
                version=store.get_rule_version(),
                exec_id=self._fold_run_id(),
                store=store,
            )
            logger.info("实体归化启用: mode=%s version=%s exec_id=%s",
                        cfg.mode, cfg.version, self._fold_ctx.exec_id)
        except Exception:
            logger.exception("归化初始化失败，本批按未启用处理")
            self._fold_ctx = None

    def _fold_exit(self) -> None:
        """批末：落 shadow 对照行，清上下文。"""
        ctx = self._fold_ctx
        self._fold_ctx = None
        if not ctx or not ctx.experiments:
            return
        try:
            for row in ctx.experiments:
                ctx.store.write_shadow_diff(ctx.exec_id, row)
        except Exception:
            logger.exception("shadow 对照落库失败（不影响业务）")

    def _fold_migration_ready(self) -> bool:
        """迁移自检：新链依赖的两列必须在。没跑迁移就绝不进 shadow/active。"""
        try:
            rows = self._db.execute(
                """SELECT count(*) AS n FROM information_schema.columns
                   WHERE table_name = 'kb_entities'
                     AND column_name IN ('deleted_at', 'merged_into')"""
            )
            return bool(rows and int(rows[0]["n"]) == 2)
        except Exception:
            return False

    def _fold_run_id(self) -> str:
        """本次运行身份：batch 取 kb_batch_state.exec_id，取不到就临时生成。"""
        try:
            rows = self._db.execute("SELECT exec_id FROM kb_batch_state WHERE id = 1")
            if rows and rows[0].get("exec_id"):
                return str(rows[0]["exec_id"])
        except Exception:
            logger.debug("kb_batch_state.exec_id 不可读（迁移未跑？）")
        return str(uuid.uuid4())

    def _sync_entity_type(self, entity_id: str, name: str, entity_type: str) -> None:
        """把本次 LLM 判断的类型同步回库。

        库里实体的类型原本在首次入库时就冻结了（同名命中只沿用旧类型），
        于是一个实体的类型取决于「第一次」那次判断的质量。现在改为：本次判断
        与库内不一致就以本次为准更新——类型属于可修正的观测，不是主键。

        判不出类型（空 / ? / unknown / n/a → other）时绝不覆盖库内的明确类型，
        否则模型一次没看清就会把 person 冲成 other。整个方法是 best-effort：
        类型同步失败只记 warning，绝不能打断入库。
        """
        try:
            eid = str(entity_id or "").strip()
            if not eid:
                return
            new_type = normalized_type(entity_type)
            if not new_type or new_type == "other":
                return
            rows = self._db.execute(
                """SELECT entity_type FROM kb_entities
                   WHERE id = %s AND deleted_at IS NULL""",
                (eid,),
            )
            if not rows:
                return  # 查不到 = 已软删/不存在，不写
            old_raw = rows[0]["entity_type"]
            if normalized_type(old_raw) == new_type:
                return
            # entity_type 是 varchar(50)：超长会抛错并拖垮整批，写入前先截断
            new_type = new_type[:50]
            self._db.execute(
                """UPDATE kb_entities SET entity_type = %s, updated_at = NOW()
                   WHERE id = %s AND deleted_at IS NULL""",
                (new_type, eid),
            )
            logger.info("实体类型更新: %r %s → %s", (name or "").strip(), old_raw, new_type)
        except Exception:
            logger.warning("实体类型同步失败（不影响入库）: id=%r name=%r",
                           entity_id, name, exc_info=True)

    def _resolve_entity(self, name, entity_type, use_id, name_emb_cache, name_to_id) -> str:
        """实体槽解析入口，按模式分流。

        - 未启用：直接 legacy（零行为变化）
        - shadow：业务走 legacy，新链只跑旁路，结果批末落 shadow_diff
        - active：走新链
        """
        ctx = self._fold_ctx
        if ctx is None:
            eid = self._resolve_entity_legacy(name, entity_type, use_id,
                                              name_emb_cache, name_to_id)
            self._sync_entity_type(eid, name, entity_type)
            return eid

        if ctx.mode == "shadow":
            # 先看库里有没有这个精确名字，才能在事后分清 legacy 是复用还是新建
            # （legacy 两种情况都返回 eid，光看返回值分不出来）
            existed = bool(self._db.execute(
                """SELECT id FROM kb_entities
                   WHERE bank_id = 'default' AND name = %s AND deleted_at IS NULL LIMIT 1""",
                ((name or "").strip(),),
            ))
            eid = self._resolve_entity_legacy(name, entity_type, use_id,
                                              name_emb_cache, name_to_id)
            try:
                seen = self._resolve_entity_new(name, entity_type, use_id,
                                                name_emb_cache, name_to_id, dry=True)
                ctx.experiments.append(ShadowRow(
                    raw_name=(name or "").strip(),
                    entity_type=normalized_type(entity_type),
                    channel=seen["channel"],
                    fold_key=seen["fold_key"],
                    current_entity_id=eid or None,
                    shadow_entity_id=seen["entity_id"] or None,
                    current_action=self._ACTION_REUSED if existed else self._ACTION_CREATED,
                    shadow_action=seen["action"],
                    diff_class=seen["diff_class"],
                    action_idx=ctx.action_idx,
                ))
            except Exception:
                logger.exception("shadow 旁路失败（不影响业务）")
            ctx.action_idx += 1
            self._sync_entity_type(eid, name, entity_type)
            return eid

        result = self._resolve_entity_new(name, entity_type, use_id,
                                          name_emb_cache, name_to_id, dry=False)
        self._fold_write_audit(name, entity_type, result)
        self._sync_entity_type(result["entity_id"], name, entity_type)
        return result["entity_id"]

    def _resolve_entity_new(self, name, entity_type, use_id, name_emb_cache,
                            name_to_id, dry: bool) -> dict:
        """新链解析：缓存 → use_id（跟随 merged_into）→ 同名兜底（同类型优先）
        → alias → case_only → 新建。

        返回 {"entity_id", "action", "channel", "fold_key", "hit_layer",
              "diff_class", "candidates", "type_hit"}。type_hit 是「实际命中实体的
        类型」，拿不到时为空串——审计靠它区分「要什么类型」和「拿到了什么类型」。

        dry=True 只读：不建实体、不写 alias、不更新任何缓存。
        guardable（fold_key 相同但需裁决）本版**不自动合并**，只记录 channel，
        由 shadow 期攒够样本后再上 decision 通道。
        """
        raw = (name or "").strip()
        blank = {"entity_id": "", "action": self._ACTION_SKIP, "channel": "none",
                 "fold_key": None, "hit_layer": "none", "diff_class": None,
                 "candidates": [], "type_hit": ""}
        if not raw:
            return blank

        etype = normalized_type(entity_type)
        ctx = self._fold_ctx

        def result(eid, action, hit_layer, channel="none", fk=None, diff=None,
                   cand=None, type_hit=""):
            return {"entity_id": eid, "action": action, "channel": channel,
                    "fold_key": fk, "hit_layer": hit_layer, "diff_class": diff,
                    "candidates": cand or [], "type_hit": type_hit or ""}

        # 0a) 幂等：同一次运行里这个 (名字, type) 是否已经处理过
        #     命中就复用当时的结果，既不重复建实体，也不重复写审计。
        key = None
        if not dry and ctx is not None:
            key = idempotency_key(ctx.exec_id, raw, etype)
            try:
                prev = ctx.store.get_audit(key)
            except Exception:
                logger.exception("查幂等审计失败，按未处理继续")
                prev = None
            if prev:
                return result(str(prev["final_entity_id"] or ""),
                              prev["action"] or self._ACTION_REUSED,
                              prev["hit_layer"] or "cache",
                              channel=prev["channel"] or "none",
                              fk=prev["fold_key"],
                              # 重放：type_hit 取当时那条审计记下的真值（老行可能为空）
                              type_hit=str(prev.get("type_hit") or ""))

        # 0b) 批内缓存（键带 type）
        if not dry and ctx is not None:
            cached = ctx.entity_by_key.get((raw, etype))
            if cached:
                return result(cached, self._ACTION_REUSED, "cache",
                              type_hit=ctx.entity_type_by_key.get((raw, etype), ""))

        # 1) LLM 指定的 use_id
        use_id = str(use_id or "").strip()
        if use_id and use_id.lower() != "new":
            rows = self._db.execute(
                """SELECT id, name, entity_type, deleted_at, merged_into FROM kb_entities
                   WHERE id::text = %s AND bank_id = 'default' LIMIT 1""",
                (use_id,),
            )
            if rows:
                r = rows[0]
                # 软删但有去向 → 跟一跳（只跟一跳：链的压平由 cleanup 负责，
                # 这里连跳会掩盖未压平的存量问题）。不跟随的话 use_id 一旦撞到
                # 历史被并实体，实体位就空了，而它其实有明确的存活归宿。
                if r["deleted_at"] is not None and r.get("merged_into"):
                    follow = self._db.execute(
                        """SELECT id, name, entity_type, deleted_at FROM kb_entities
                           WHERE id = %s AND bank_id = 'default' LIMIT 1""",
                        (str(r["merged_into"]),),
                    )
                    r = follow[0] if follow else None
                # 跟随后的实体同样要过 deleted_at 校验（可能跟到另一个墓碑）
                hit_type = normalized_type(r["entity_type"]) if r is not None else ""
                if r is not None and r["deleted_at"] is None:
                    if hit_type == etype:
                        eid = str(r["id"])
                        if not dry:
                            self._fold_remember(ctx, name_to_id, raw, etype, eid, hit_type)
                        return result(eid, self._ACTION_REUSED, "use_id",
                                      type_hit=hit_type)
                    # 命中活实体但类型不符：模型显式指了 id，仍按原语义挂起人工裁决
                    if not dry:
                        self._fold_raise_unresolved(raw, etype, "conflict_type",
                                                    hit_layer="use_id")
                    return result("", "conflict_type", "use_id",
                                  diff="type_or_softdelete", type_hit=hit_type)
                # 跟不到存活实体（原行已删且无去向，或跟到另一个墓碑）→ 软删冲突
                if not dry:
                    self._fold_raise_unresolved(raw, etype, "conflict_soft_deleted",
                                                hit_layer="use_id")
                return result("", "conflict_soft_deleted", "use_id",
                              diff="type_or_softdelete", type_hit=hit_type)

        # 2) 同名兜底（不再按类型卡死）
        #    旧逻辑先做「同名跨类型预查」：库里存在同名但目标 type 无行 → 直接
        #    conflict_type 返回空 id，实体从 entity_ids 里消失（不建不复用）。
        #    实体名完全一致就是同一个东西（与 legacy 同名兜底同口径），类型只是
        #    自由词，模型给错类型不该让实体位丢掉。所以这里改成：
        #      · 同名存在 → 一律复用，**保留库里类型**（不覆盖、不改写）
        #      · 命中行里同类型优先（lower/trim 归一后比对，'?'/'unknown' 视作 other）
        #      · 类型不一致时记一条 same_name 人工裁决信号（真冲突留待裁决，
        #        不在本步丢弃实体）；etype 为 other 时类型本身不可信，跳过判定
        #    这一步同时吸收了原来的「exact canonical（带 type）」查询：同名行
        #    不存在时那条 SQL 也必然查不到，合并后只剩一次查询。
        same = self._db.execute(
            """SELECT id, entity_type FROM kb_entities
               WHERE bank_id = 'default' AND name = %s AND deleted_at IS NULL
               ORDER BY (lower(btrim(coalesce(entity_type, ''))) = %s) DESC NULLS LAST, id
               LIMIT 5""",
            (raw, etype),
        )
        if same:
            hit = same[0]
            hit_type = normalized_type(hit["entity_type"])
            eid = str(hit["id"])
            type_match = hit_type == etype
            if not dry:
                # 同类型复用：模型判了 new 但同名实体已在 → 记信号供下次候选提示。
                # 跨类型复用：真·同名不同义的唯一线索，也要记（etype=other 除外，
                # 那种情况类型本身没有信息量，记了只会污染裁决队列）。
                if type_match or etype != "other":
                    self._mark_same_name_conflict(raw, etype)
                self._fold_remember(ctx, name_to_id, raw, etype, eid, hit_type)
            return result(eid, self._ACTION_REUSED, "canonical",
                          diff=None if type_match else "cross_type",
                          type_hit=hit_type)

        # 3) alias 表（名字级：别名不跟类型走，类型是自由词，带上会漏）
        #    ORDER BY 给确定性：同一次解析不能因为库里的物理行序抖动而换目标。
        #    优先级 = 本次类型匹配 > 未失效 > 实体存活 > 兜底列。
        #    兜底列不用 id —— kb_entity_alias 没有 id 列（主键是
        #    (bank_id, entity_type, alias_name)），用 created_at + entity_id 定序。
        #    JOIN kb_entities 是为了排除 deleted_at 的墓碑；唯一例外是带
        #    merged_into 的墓碑——留着才能在下面跟一跳找到存活实体。
        alias_hit = self._db.execute(
            """SELECT a.entity_id, e.entity_type, e.deleted_at, e.merged_into
               FROM kb_entity_alias a
               JOIN kb_entities e ON e.id = a.entity_id AND e.bank_id = a.bank_id
               WHERE a.bank_id = 'default' AND a.alias_name = %s
                 AND (e.deleted_at IS NULL OR e.merged_into IS NOT NULL)
               ORDER BY (a.entity_type = %s) DESC NULLS LAST,
                        (a.invalidated_at IS NULL) DESC,
                        (e.deleted_at IS NULL) DESC,
                        a.created_at,
                        a.entity_type,
                        a.entity_id
               LIMIT 1""",
            (raw, etype),
        )
        if alias_hit:
            a = alias_hit[0]
            a_type = normalized_type(a["entity_type"])
            a_eid = str(a["entity_id"])
            if a["deleted_at"] is not None and a.get("merged_into"):
                # 别名指向已并实体：跟一跳（与 use_id 同口径），跟完再校验存活
                follow = self._db.execute(
                    """SELECT id, entity_type, deleted_at FROM kb_entities
                       WHERE id = %s AND bank_id = 'default' LIMIT 1""",
                    (str(a["merged_into"]),),
                )
                if follow and follow[0]["deleted_at"] is None:
                    a_eid = str(follow[0]["id"])
                    a_type = normalized_type(follow[0]["entity_type"])
                else:
                    a_eid = ""
            if a_eid:
                if not dry:
                    self._fold_remember(ctx, name_to_id, raw, etype, a_eid, a_type)
                return result(a_eid, self._ACTION_REUSED, "alias", type_hit=a_type)
            # 别名目标已彻底消失：按未命中继续往下走，绝不返回空 id 丢实体
            logger.debug("别名 %r 指向的实体已软删且无存活去向，按未命中继续", raw)

        # 4) case_only：同类型下仅大小写不同
        rows = self._db.execute(
            """SELECT id, name, entity_type FROM kb_entities
               WHERE bank_id = 'default' AND entity_type = %s AND lower(name) = lower(%s)
                 AND deleted_at IS NULL LIMIT 5""",
            (etype, raw),
        )
        if rows:
            if len(rows) == 1 and fold_pair(rows[0]["name"], raw) == "case_only":
                eid = str(rows[0]["id"])
                hit_type = normalized_type(rows[0]["entity_type"])
                if not dry:
                    self._fold_remember(ctx, name_to_id, raw, etype, eid, hit_type)
                    self._fold_write_alias(etype, raw, eid)
                return result(eid, self._ACTION_REUSED, "case_only", channel="case_only",
                              type_hit=hit_type)
            if not dry:
                self._fold_raise_unresolved(raw, etype, "conflict_multi", hit_layer="case_only")
            return result("", "conflict_multi", "case_only",
                          channel="case_only", diff="case_multi")

        # 5) guardable：fold_key 相同但需裁决 —— 本版只观察，不自动合并
        fk = _fold_key_calc(raw)
        fk_hit = self._fold_find_by_fold_key(etype, fk, exclude_name=raw)
        channel = "guardable" if fk_hit else "none"
        diff = "fold_key_match" if fk_hit else None

        # 6) 新建
        #    type_hit 语义：新建没有命中实体，只有 fold_key 候选时才有个类型可言
        #    （候选本来就按 entity_type = etype 筛出来的）。其余一律留空。
        new_type_hit = etype if fk_hit else ""
        if dry:
            return result("", self._ACTION_CREATED, "none", channel=channel,
                          fk=fk, diff=diff, cand=[c["id"] for c in fk_hit],
                          type_hit=new_type_hit)

        emb = (name_emb_cache or {}).get(raw)
        if not emb:
            # 预 embed 表里没有 = 本批没覆盖到这个名字。落 NULL 会让语义检索永久缺失，
            # 所以这里不建：整批按 transient 失败重试。
            raise RuntimeError("实体名未预 embed，拒绝以 NULL 向量新建: %r" % raw)
        # 并发保护：上面各层都查不到同名，另一批可能在这之间插了同名行 ——
        # 唯一索引会挡住本条 INSERT。撞了就重查复用（类型取库里真值写审计），
        # 重查也找不到（对方刚软删）才把原异常抛出去，绝不返回空 id。
        try:
            rows = _insert_entity_guarded(self._db, raw, etype, emb)
        except psycopg2.errors.UniqueViolation:
            hit = _find_live_entity_by_name_ci(self._db, raw)
            if hit is None:
                raise
            eid = str(hit["id"])
            hit_type = normalized_type(hit["entity_type"])
            if not dry:
                self._fold_remember(ctx, name_to_id, raw, etype, eid, hit_type)
            logger.warning("新建实体 %r 撞同名唯一索引，复用并发建出的实体 %s", raw, eid)
            return result(eid, self._ACTION_REUSED, "canonical", channel=channel,
                          fk=fk, diff=diff, type_hit=hit_type)
        eid = str(rows[0]["id"]) if rows else ""
        if eid:
            self._fold_remember(ctx, name_to_id, raw, etype, eid, new_type_hit)
        return result(eid, self._ACTION_CREATED, "none", channel=channel, fk=fk,
                      diff=diff, type_hit=new_type_hit)

    def _fold_find_by_fold_key(self, etype: str, fk: str, exclude_name: str) -> list[dict]:
        """按 fold_key 找同类型的候选实体。

        kb_entities 没有 fold_key 列，这里在内存里算（实体量 800+ 时一次全扫可接受）。
        后续若实体量上千，改成落一列 fold_key + 索引。
        """
        rows = self._db.execute(
            """SELECT id, name FROM kb_entities
               WHERE bank_id = 'default' AND entity_type = %s AND deleted_at IS NULL""",
            (etype,),
        )
        hits = []
        for r in rows or []:
            if r["name"] == exclude_name:
                continue
            if _fold_key_calc(r["name"]) == fk:
                hits.append({"id": str(r["id"]), "name": r["name"]})
        return hits

    @staticmethod
    def _fold_remember(ctx, name_to_id, raw: str, etype: str, eid: str,
                       type_hit: str | None = None) -> None:
        """登记三层缓存：实体槽（带 type）、命中类型、端点槽（沿用旧语义，按裸名）。

        type_hit 单独存一份：同名跨类型复用后 etype 与库里类型不同，审计要真值。
        """
        if ctx is not None:
            ctx.entity_by_key[(raw, etype)] = eid
            if type_hit:
                ctx.entity_type_by_key[(raw, etype)] = type_hit
        if name_to_id is not None:
            name_to_id[raw] = eid

    def _fold_write_audit(self, raw: str, entity_type: str, result: dict) -> None:
        """active 期每次实体槽解析写一条 committed 审计。

        shadow 期不写（走 shadow_diff）；写失败直接抛 —— 审计是 active 的
        可追溯底线，宁可不做也不能悄悄丢。
        """
        ctx = self._fold_ctx
        if not ctx or ctx.mode != "active" or not raw:
            return
        etype = normalized_type(entity_type)
        try:
            ctx.store.write_audit({
                "mode": ctx.mode,
                "channel": result.get("channel") or "none",
                "action": result.get("action") or self._ACTION_REUSED,
                "hit_layer": result.get("hit_layer"),
                "raw_name": (raw or "").strip(),
                "fold_key": result.get("fold_key"),
                "final_entity_id": result.get("entity_id") or None,
                "candidates": result.get("candidates") or [],
                "candidate_count": len(result.get("candidates") or []),
                "source_fact": {"raw_name": (raw or "").strip(), "entity_type": etype},
                "type_wanted": etype,
                # type_hit = 实际命中实体的类型（同名跨类型复用时与 type_wanted 不同，
                # 这正是要观测的信号）。拿不到就留空：绝不能拿 etype 冒充，
                # 否则两列恒等，跨类型复用永远看不出来。
                "type_hit": (result.get("type_hit") or "").strip(),
                "exec_id": ctx.exec_id,
                "idempotency_key": idempotency_key(ctx.exec_id, raw, etype),
                "fold_rule_version": ctx.version,
            })
        except Exception:
            logger.exception("写归化审计失败（active 必须中止本批）")
            raise

    def _fold_write_alias(self, etype: str, alias: str, eid: str) -> None:
        ctx = self._fold_ctx
        if not ctx:
            return
        try:
            ctx.store.write_alias(bank_id="default", entity_type=etype,
                                  alias_name=alias, entity_id=eid, source="fold")
        except Exception:
            logger.exception("写 alias 失败（不影响本次复用）")

    def _fold_raise_unresolved(self, raw: str, etype: str, reason: str,
                               hit_layer: str = "none") -> None:
        """active 下把拿不准的情况挂起：fact 照常入库，实体位空着。"""
        ctx = self._fold_ctx
        if not ctx:
            return
        try:
            ctx.store.write_unresolved(
                bank_id="default", raw_name=raw, reason=reason, entity_type=etype,
                hit_layer=hit_layer, exec_id=ctx.exec_id,
            )
        except Exception:
            logger.exception("写 unresolved 失败")

