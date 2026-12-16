"""Memoriae (白泽) — knowledge base engine.

Ties together: DB connection, embedding, fact extraction, prefetch.
Facts are transient (not stored). Only observations persist.
"""

import hashlib
import json
import logging
import os
import re
import threading
import time

try:
    from .llm import chat_text
except ImportError:  # 独立脚本加载（无包上下文）时走平铺导入
    from llm import chat_text

try:
    from .consolidation import ConsolidationUnsure
except ImportError:  # 同上
    from consolidation import ConsolidationUnsure

try:
    from .lexical import mmr_select
except ImportError:  # 同上
    from lexical import mmr_select

logger = logging.getLogger(__name__)

try:
    from .notify import send_alert
except ImportError:  # 以顶层模块方式导入（单测直接 import memoriae）
    from notify import send_alert

# 积压告警档位：未处理 turns 达到档位就发一次告警（1500 / 3000 / 6000）
_BACKLOG_TIERS = (1500, 3000, 6000)

# 同一批 turns 连续判 unsure 这么多次就放弃（标 processed），避免永久卡队列
_UNSURE_MAX_STRIKES = 3

# ── 手工提交（memoriae_submit）的两个规模参数 ────────────────────────────
#
# 为什么需要区分长短文：submit 原本借用对话抽取提示词（batch_extract.txt），
# 它的收录标准是「用户偏好/项目约定/工具环境/踩坑知识」，不含政策文件、调研
# 报告这类文档。历史样本里短提交几乎全部只产出 1 条 fact——模型只能压缩或
# 丢弃。改用 doc_extract.txt 后同一份文档能按章节逐个出条（一个要点一条事实）。
#
# 阈值 400 的依据：短提交与真文档之间有明显的规模空档，400 取在空档中点，
# 两类样本都不容易贴边误判。
# 不统一走文档提示词的理由：短提交常是「帮我查一下…」这类单次操作或闲聊，
# 对话提示词有专门的「不提取寒暄/单次操作/暂态」条款，文档提示词没有；
# 且文档提示词开头就写「这是一份完整文档，不要概括成一条」，会把一句话偏好
# 拆成碎片。两类提示词各自对齐自己的输入形态。
_DOC_MODE_MIN_CHARS = 400

# 每批整理的事实条数。依据 logs/agent.log* 里 22 条 [consolidate] 完成记录：
#   8 条→165.2s，10 条→268.9s/283.5s，11 条→612.9s（唯一一次越过 420s），
#   13 条→261.4s/309.8s，17 条→264.2s。
# 工具调用硬上限 420s（agent/tool_executor.py _DEFAULT_CONCURRENT_TOOL_TIMEOUT_S），
# 取 8 而不是 10：10 条那两样本已用掉 68% 预算，只剩 136s 余量，而 11 条那次
# 直接翻了 2 倍多。批越小，单批撞上限的概率越低；代价只是批数变多（总耗时本来
# 就超 420s，见 submit 返回语里的说明），而单批失败的影响面也更小。
_CONSOLIDATE_BATCH_SIZE = 8


# 中文敏感描述补充规则（与 batch_process 消毒共用）
_CN_SENSITIVE = re.compile(
    r'(?:密码|口令|密钥|秘钥|api[_-]?key|token|secret|私钥|证书|授权码)'
    r'(?:\s*是|\s*[:=]|\s*为)?'
    r'(?:\s*["\'‘’“”]?)\s*'
    r'[A-Za-z0-9+/=_\-]{8,}'
)


# 消毒要扫的字段：正文 + 四个结构槽（只扫 t 的话，密钥写进 subject/object 会直接入库）
_SANITIZE_FIELDS = ("t", "subject", "predicate", "object", "since")


def _sanitize_facts(facts: list[dict]) -> list[dict]:
    """消毒：跳过含敏感/危险内容的事实。扫描 fact 的所有字符串字段。"""
    try:
        from tools.threat_patterns import scan_for_threats
    except ImportError:
        logger.warning("threat_patterns 不可用，跳过消毒")
        return facts
    cleaned = []
    for f in facts:
        hits = []
        try:
            for key in _SANITIZE_FIELDS:
                val = f.get(key)
                if not isinstance(val, str) or not val:
                    continue
                hits.extend(scan_for_threats(val, scope="strict"))
                if _CN_SENSITIVE.search(val):
                    hits.append("cn_sensitive_secret")
        except Exception:
            # 单条扫描异常不拖垮整批，但保守起见按「有风险」处理
            logger.exception("消毒扫描异常，跳过该条事实")
            hits.append("scan_error")
        if hits:
            logger.warning(
                f"消毒拦截 fact (hits: {sorted(set(hits))}): {str(f.get('t', ''))[:80]}"
            )
            continue
        cleaned.append(f)
    if len(cleaned) != len(facts):
        logger.info(f"消毒: {len(facts) - len(cleaned)}/{len(facts)} 条事实被拦截")
    return cleaned

_PREFETCH_SUMMARIZE_PATH = os.path.join(
    os.path.dirname(__file__), "prompts", "prefetch_summarize.txt"
)


def _sanitize(text: str) -> str:
    """Strip blank lines and excessive whitespace."""
    if not text:
        return ""
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


# ── 入队过滤：白泽只收「用户说的话 + 助手最后回复」 ──────────────────────
# 机器消息（系统通知、委托回报、后台进程输出、cron 提示、图片描述）整轮不进。
_MACHINE_TURN_PREFIXES = (
    "[ASYNC DELEGATION",
    "[IMPORTANT:",
    "[dsh 任务完成]",
    "[System note:",
    "[Note: model was just switched",
    "[Gateway restarted",
    "♻ Gateway restarted",
    "Cronjob Response:",
    "Review the conversation",
    "[The user sent",
)
# 用户消息里系统拼的尾巴：从标记处截断
_USER_TAIL_MARKERS = (
    "User correction during the turn:",
    "Gateway message origin (JSON data",
)
# 前缀块：只删第一行块，留用户自己写的话（如 "[Image: /x.png]\n看看这个"）
_USER_LEAD_BLOCKS = ("[Image:", "[Replying to:")


def _user_text_of(user_content: str) -> str:
    """抽出用户亲手打的那句话；不是用户发起的轮次（机器消息）返回空串。"""
    s = (user_content or "").strip()
    if not s or s.startswith(_MACHINE_TURN_PREFIXES):
        return ""
    for marker in _USER_TAIL_MARKERS:
        i = s.find(marker)
        if i >= 0:
            s = s[:i].strip()
    if s.startswith(_USER_LEAD_BLOCKS):
        nl = s.find("\n")
        s = s[nl + 1:].strip() if nl >= 0 else ""
    return s


class MemoriaeEngine:
    """Core engine — instantiated per session. Manages DB, embedding, extraction."""

    def __init__(self, db, config, embedding, llm_spec):
        self._db = db
        self._cfg = config
        self._embedding = embedding
        self._llm_spec = llm_spec

        # Lazy-init after constructor (needs prompt file path)
        self._extractor = None
        self._consolidation = None
        # 字面检索索引（LexicalIndex）随 searcher 一起注入，MMR 复用它的 token 缓存
        self._lexical_index = None
        self._searcher = None
        self._insight = None
        self._closing = False
        # shutdown 等不到批线程收尾时置 TRUE，由批线程自己关闭连接池
        self._defer_db_close = False

        # Prefetch summarization prompt
        self._prefetch_summarize_prompt = ""

        # Batch thread guard
        self._batch_lock = threading.Lock()
        self._batch_thread: threading.Thread | None = None
        # insight 线程互斥：两次 batch 挨得近时，避免两个归纳线程读同一水位重复合成
        self._insight_lock = threading.Lock()

        # 积压告警：已告警到的档位（0=未告警）；回落到最低档位以下时重置
        self._backlog_alerted = 0
        # 整理拿不准的连续次数，按「同一批 turns」的指纹计数
        self._unsure_strikes: dict[str, int] = {}

        # 手工提交的在途去重：内容 sha256 → 开始时间。
        # 工具超时后 worker 仍在跑，模型重试会带着同样的原文再来一次；没有这道锁
        # 就会把同一份内容写两遍（324s+ 的批次完全可能在 420s 超时之后才写完）。
        self._submit_lock = threading.Lock()
        self._submit_inflight: dict[str, float] = {}

        # Prefetch dedup
        self._prefetch_turn = 0
        self._recently_injected: dict[str, int] = {}

    def init_extractor(self, extractor):
        self._extractor = extractor

    def init_consolidation(self, consolidation):
        self._consolidation = consolidation

    def init_searcher(self, searcher):
        self._searcher = searcher
        # 复用 searcher 里那把索引：MMR 每轮重排几十条，现场重切也要几十毫秒，
        # 而索引里本来就存着每条观察的 token 集合，直接借来用。
        self._lexical_index = getattr(searcher, "_lexical_index", None)

    def init_insight(self, insight):
        self._insight = insight

    def reset_session(self):
        self._prefetch_turn = 0
        self._recently_injected.clear()

    # ── sync_turn ───────────────────────────────────────────────────

    def sync_turn(self, user_content: str, assistant_content: str) -> None:
        """Called after each conversation turn. Persists to DB; triggers batch when turn_count >= 20."""
        if not self._db.ready or not self._extractor:
            return
        # 只收「用户说的话 + 助手最后回复」；机器消息（通知/回报/后台输出…）整轮丢
        clean_user = _sanitize(_user_text_of(user_content)).strip()
        clean_asst = _sanitize(assistant_content or "").strip()
        if not clean_user or not clean_asst:
            return

        # 1. Write to persisted DB queue
        try:
            self._db.execute(
                "INSERT INTO memoriae_session_turns (user_content, assistant_content) VALUES (%s, %s)",
                (clean_user, clean_asst),
            )
        except Exception:
            logger.exception("Failed to enqueue turn")
            return

        # 2. Increment turn counter
        try:
            rows = self._db.execute(
                "UPDATE kb_batch_state SET turn_count = turn_count + 1 "
                "WHERE id = 1 RETURNING turn_count"
            )
            turn_count = rows[0]["turn_count"]
        except Exception:
            logger.exception("Failed to increment turn_count")
            return

        # 3. Trigger batch if threshold reached (count
        # pending turns directly instead of relying on the turn counter)
        try:
            rows = self._db.execute(
                "SELECT COUNT(*) AS cnt FROM memoriae_session_turns WHERE processed = FALSE"
            )
            pending = int(rows[0]["cnt"]) if rows else 0
        except Exception:
            logger.exception("Failed to count pending turns")
            pending = turn_count

        if pending < 20:
            return

        if self._read_paused():
            logger.info("队列消化已暂停（paused=true）：新 turn 已入队，待处理 %d 条，不触发批处理", pending)
            return

        with self._batch_lock:
            if self._batch_thread and self._batch_thread.is_alive():
                return
            self._batch_thread = threading.Thread(
                target=self.batch_process, daemon=True, name="memoriae-batch"
            )
            self._batch_thread.start()

    # ── 队列暂停接口（memoriae_queue 工具 / queue_control）────────────

    def _read_paused(self) -> bool:
        """读 kb_batch_state.paused；读不到/异常 → 当作未暂停（不阻塞主流程）。"""
        try:
            rows = self._db.execute("SELECT paused FROM kb_batch_state WHERE id = 1")
            return bool(rows and rows[0].get("paused"))
        except Exception:
            logger.exception("读取队列暂停状态失败（按未暂停处理）")
            return False

    def queue_control(self, action: str) -> str:
        """暂停 / 恢复 / 查看「队列消化」（待处理 turns 的抽取+整理+归纳）。

        action: pause | resume | status；返回 JSON 字符串（给工具层直接回给模型）。
        """
        act = (action or "").strip().lower() or "status"
        if act not in ("pause", "resume", "status"):
            return json.dumps(
                {"ok": False, "message": "action 只能是 pause / resume / status"},
                ensure_ascii=False)
        try:
            if act == "pause":
                self._db.execute("UPDATE kb_batch_state SET paused = TRUE WHERE id = 1")
            elif act == "resume":
                self._db.execute("UPDATE kb_batch_state SET paused = FALSE WHERE id = 1")
            paused = self._read_paused()
            out = {"ok": True, "paused": paused,
                   "pending_turns": self.pending_turns_count()}
            if act == "pause":
                out["message"] = "已暂停队列消化：新对话仍入队，但不再抽取/整理/归纳，直到恢复"
            elif act == "resume":
                out["message"] = "已恢复队列消化"
            else:
                out["message"] = "队列消化已暂停" if paused else "队列消化进行中"
            return json.dumps(out, ensure_ascii=False)
        except Exception as e:
            logger.exception("queue_control 失败")
            return json.dumps({"ok": False, "message": f"操作失败: {e}"}, ensure_ascii=False)

    # ── batch_process ───────────────────────────────────────────────

    def batch_process(self) -> int:
        """Extract facts from pending turns, embed, consolidate into observations."""
        if not self._extractor:
            logger.warning("batch_process called but extractor not initialized")
            return 0

        if self._read_paused():
            logger.info("队列消化已暂停（paused=true），跳过本次 batch_process")
            return 0

        # 类型拿不准的待处理项存在时，暂停后续批次。
        # 本批（触发它的那批）已经正常写完并通知，这里只挡之后的批次。
        try:
            _pend = self._db.execute(
                "SELECT 1 FROM kb_fold_unresolved WHERE bank_id = 'default' "
                "AND status = 'open' AND hit_layer = 'type_unsure' LIMIT 1"
            )
            if _pend:
                logger.warning("存在待处理的「类型拿不准」项，批处理暂停中（处理完清标记即恢复）")
                return 0
        except Exception:
            logger.exception("待处理项检查失败，继续执行")

        # stale-lock 检测：gateway 重启/进程被杀时 finally 来不及执行 →
        # processing=TRUE 残留，batch 永久卡死。正常 batch 单轮几分钟内结束，
        # started_at 超过 30 分钟
        # 视为残留锁，自动清理后再获取。
        _STALE_LOCK_SECONDS = 1800
        try:
            _stale = self._db.execute(
                "SELECT id FROM kb_batch_state WHERE id = 1 AND processing = TRUE "
                f"AND started_at < NOW() - INTERVAL '{_STALE_LOCK_SECONDS} seconds'"
            )
            if _stale:
                logger.warning(
                    f"检测到残留 batch 锁（started_at 超过 {_STALE_LOCK_SECONDS}s），自动清理"
                )
                self._db.execute(
                    "UPDATE kb_batch_state SET processing = FALSE WHERE id = 1"
                )
        except Exception:
            logger.exception("Stale batch lock check failed, continuing")

        # Acquire DB processing lock
        try:
            rows = self._db.execute(
                """UPDATE kb_batch_state
                   SET processing = TRUE, started_at = NOW()
                   WHERE id = 1 AND processing = FALSE
                   RETURNING id"""
            )
        except Exception:
            logger.exception("Failed to acquire batch lock")
            return 0

        if not rows:
            logger.info("Another batch is already running, skipping")
            return 0

        # 批号（跨进程）：kb_batch_state.batch_no 每启动一轮 +1，告警与看板都读它。
        # 该列在 queries/schema.sql 里没声明（历史漂移），取不到就按 0 继续。
        run_batch_no = 0
        try:
            _bn = self._db.execute(
                "UPDATE kb_batch_state SET batch_no = COALESCE(batch_no, 0) + 1 "
                "WHERE id = 1 RETURNING batch_no"
            )
            if _bn:
                run_batch_no = int(_bn[0]["batch_no"] or 0)
        except Exception:
            logger.warning("批号自增失败（kb_batch_state.batch_no 不可用），按 0 继续")

        def _release_lock():
            try:
                self._db.execute(
                    "UPDATE kb_batch_state SET processing = FALSE WHERE id = 1"
                )
            except Exception:
                logger.exception("Failed to release batch lock")

        def _log_batch_summary():
            """打一行批次总览。统计失败绝不影响批处理/锁释放。"""
            try:
                logger.info(
                    "[batch] 结束 批数=%d 轮数=%d 事实=%d 动作=%d 向量失败=%d 整理失败=%d 总耗时=%.1fs",
                    _stats["batches"], _stats["turns"], _stats["facts"],
                    _stats["actions"], _stats["embed_fail"], _stats["consolidate_fail"],
                    time.monotonic() - batch_t0,
                )
            except Exception:
                pass
            try:
                try:
                    from .health import log_snapshot
                except ImportError:
                    from health import log_snapshot
                log_snapshot("[batch] ")
            except Exception:
                pass

        batch_t0 = time.monotonic()
        _stats = {"batches": 0, "turns": 0, "facts": 0, "actions": 0,
                  "embed_fail": 0, "consolidate_fail": 0}

        try:
            # Process in bounded batches (20 turns per run)
            # with batch_no tracking, so a huge backlog never blows the LLM
            # call or locks the table for minutes. try/except/finally ensures
            # the DB lock is always released.
            batch_no = 1
            total_processed = 0
            while True:
                # 关闭信号：gateway 退出/淘汰会话时已在收尾，不再取新批
                if self._closing:
                    logger.info("收到关闭信号，停止续批（已处理 %d 轮）", total_processed)
                    break

                # 暂停开关：跑完当前这块就停（不标 processed、不丢队列）
                if self._read_paused():
                    logger.info("队列消化已暂停，停止续批（已处理 %d 轮）", total_processed)
                    break

                # 积压告警：只读判断 + 发告警，绝不改队列（不标 processed、不跳过）。
                # 每块查一次 COUNT/MIN，开销可忽略；任何异常只记日志。
                self._check_backlog(run_batch_no)

                # Fetch next batch of unprocessed turns
                try:
                    rows = self._db.execute(
                        "SELECT id, user_content, assistant_content FROM memoriae_session_turns "
                        "WHERE processed = FALSE ORDER BY id LIMIT 20"
                    )
                except Exception:
                    logger.exception("Failed to query pending turns")
                    raise

                if not rows:
                    break

                n = len(rows)
                logger.info(f"Batch {batch_no}: processing {n} pending turns")

                # 1. Extract facts from this batch (no entities)
                turns_data = [(r["user_content"], r["assistant_content"]) for r in rows]
                try:
                    facts = self._extractor.batch_extract(turns_data)
                except Exception:
                    logger.exception("Batch extraction failed")
                    raise

                _stats["batches"] += 1
                _stats["turns"] += n
                _stats["facts"] += len(facts) if facts else 0

                if not facts:
                    logger.warning(f"Batch {batch_no} extracted 0 facts from {n} turns, marking processed")
                    for row in rows:
                        self._mark_processed(row["id"])
                    total_processed += n
                    batch_no += 1
                    continue

                # 2. 消毒（统一走 _sanitize_facts，扫描正文与四个结构槽）
                facts = _sanitize_facts(facts)
                if not facts:
                    logger.warning("消毒后所有事实均被拦截，标记 processed")
                    for row in rows:
                        self._mark_processed(row["id"])
                    total_processed += n
                    batch_no += 1
                    continue

                # 3. Embed facts
                texts = [f["t"] for f in facts]  # {"t": "...", "f": "user/assistant"}
                try:
                    embeddings = self._embedding.embed(texts)
                except Exception:
                    logger.exception("Embedding failed")
                    _stats["embed_fail"] += 1
                    embeddings = [None] * len(facts)

                # Attach embeddings to facts
                for i, emb in enumerate(embeddings):
                    facts[i]["embedding"] = emb

                # 4. Consolidation (creates/updates observations, entities handled inside)
                consolidation_ok = True
                if self._consolidation:
                    try:
                        count = self._consolidation.run(facts)
                        if count > 0:
                            logger.info(f"Consolidation: {count} 个动作")
                            _stats["actions"] += count
                    except ConsolidationUnsure as e:
                        # 整理拿不准：consolidation 已保证一个动作都没执行（库零写入）。
                        # turns 保持未处理，等人工介入；同一批连续 _UNSURE_MAX_STRIKES
                        # 次仍拿不准才放弃（标 processed），避免模型偶尔乱填把队列卡死。
                        strikes = self._bump_unsure_strikes(rows)
                        self._alert_unsure(run_batch_no, batch_no, e.reasons, strikes, n)
                        if strikes < _UNSURE_MAX_STRIKES:
                            # 本轮到此为止：不再续批，免得同一批在几分钟内被反复重跑
                            logger.warning(
                                "Batch %s 整理拿不准（第 %d/%d 次），本批 %d 轮保持未处理",
                                batch_no, strikes, _UNSURE_MAX_STRIKES, n,
                            )
                            return total_processed
                        logger.error(
                            "Batch %s 连续 %d 次整理拿不准，按超限标记 processed（本批事实丢弃）",
                            batch_no, strikes,
                        )
                    except Exception:
                        logger.exception("Consolidation 失败，本轮 turns 留待下次重试")
                        _stats["consolidate_fail"] += 1
                        consolidation_ok = False

                if not consolidation_ok:
                    raise RuntimeError("Consolidation failed, leaving turns for retry")

                # 5. Mark turns as processed (facts are discarded)
                for row in rows:
                    self._mark_processed(row["id"])
                self._unsure_strikes.pop(self._strike_key(rows), None)

                total_processed += n
                batch_no += 1
                # Loop continues until a batch query returns empty.

            # Reset counters + release lock
            self._db.execute(
                "UPDATE kb_batch_state SET turn_count = 0, "
                "last_batch_time = NOW(), processing = FALSE WHERE id = 1"
            )

            logger.info(f"Batch complete: {total_processed} turns processed")

            # 归纳层：独立线程，放在计数器重置之后——失败也不影响任何 turn 语义
            self._kick_insight_thread()

            return total_processed

        except Exception:
            logger.exception("Fatal error in batch_process — releasing lock")
            _release_lock()
            return 0
        finally:
            # Always release the DB processing lock, even on early returns.
            try:
                self._db.execute(
                    "UPDATE kb_batch_state SET processing = FALSE WHERE id = 1"
                )
            except Exception:
                logger.exception("Failed to release batch lock in finally")

            # shutdown 已经放弃等我们了：由批线程自己收尾关闭连接池，
            # 避免“库已关闭”把正在跑的批打断、把批锁卡住。
            if self._defer_db_close and self._db:
                self._defer_db_close = False
                try:
                    self._db.close()
                    logger.info("批处理已收尾，关闭数据库连接池")
                except Exception:
                    logger.exception("批处理收尾关闭连接池失败")

            # 批次总览：放在锁释放与连接池收尾之后，统计绝不影响锁时机
            _log_batch_summary()

    def _mark_processed(self, turn_id: int):
        try:
            self._db.execute(
                "UPDATE memoriae_session_turns SET processed = TRUE WHERE id = %s",
                (turn_id,),
            )
        except Exception:
            logger.exception(f"Failed to mark turn {turn_id} as processed")

    # ── 积压告警 / 整理拿不准 ───────────────────────────────────────

    @staticmethod
    def _strike_key(rows) -> str:
        """同一批 turns 的指纹：首尾 id + 条数（批总取最旧的 20 条，集合稳定）。"""
        return f"{rows[0]['id']}-{rows[-1]['id']}-{len(rows)}"

    def _bump_unsure_strikes(self, rows) -> int:
        """同一批 turns 又判了一次 unsure，返回累计次数。"""
        key = self._strike_key(rows)
        n = self._unsure_strikes.get(key, 0) + 1
        if len(self._unsure_strikes) > 64:   # 长期运行不留垃圾
            self._unsure_strikes.clear()
        self._unsure_strikes[key] = n
        return n

    def _check_backlog(self, run_batch_no: int) -> None:
        """积压告警：未处理 turns 达到档位（1500/3000/6000）时发一次告警。

        只告警、不改数据——绝不标记 processed、不跳过、不丢队列。
        同一档位只告警一次；积压回落到最低档位以下时重置档位记忆。
        任何异常（查库/发消息）只记日志，不影响批处理。
        """
        try:
            rows = self._db.execute(
                "SELECT COUNT(*) AS cnt, MIN(created_at) AS oldest "
                "FROM memoriae_session_turns WHERE processed = FALSE"
            )
            if not rows:
                return
            pending = int(rows[0]["cnt"] or 0)
            if pending < _BACKLOG_TIERS[0]:
                self._backlog_alerted = 0
                return
            tier = max(t for t in _BACKLOG_TIERS if pending >= t)
            if tier <= self._backlog_alerted:
                return
            self._backlog_alerted = tier
            oldest = rows[0].get("oldest")
            oldest_text = oldest.isoformat() if hasattr(oldest, "isoformat") else str(oldest or "未知")
            logger.warning("积压告警：未处理 %d 条（档位 %d）", pending, tier)
            send_alert(
                "白泽积压告警\n"
                f"当前积压: {pending} 条未处理\n"
                f"批次号: #{run_batch_no}\n"
                f"最早一条待处理: {oldest_text}",
                getattr(self._cfg, "alert_cmd", ""),
            )
        except Exception:
            logger.exception("积压检查/告警失败（不影响批处理）")

    def _alert_unsure(self, run_batch_no: int, block_no: int, reasons,
                      strikes: int, n_turns: int) -> None:
        """整理拿不准 → 发告警：批号 + 原因 + 已连续几次。失败只记日志。"""
        try:
            reasons = list(reasons or [])
            lines = [f"· {r}" for r in reasons[:8]]
            if len(reasons) > 8:
                lines.append(f"…（还有 {len(reasons) - 8} 条）")
            body = (
                "白泽整理拿不准：整批未写入\n"
                f"批次号: #{run_batch_no}（本轮第 {block_no} 块）\n"
                f"涉及 {n_turns} 条 turns，保持未处理\n"
                f"连续拿不准: 第 {strikes}/{_UNSURE_MAX_STRIKES} 次\n\n"
                "拿不准的原因:\n" + ("\n".join(lines) or "·（模型没给原因）")
            )
            if strikes >= _UNSURE_MAX_STRIKES:
                body += (f"\n\n已达 {_UNSURE_MAX_STRIKES} 次上限，本批按超限标记 processed"
                         "（内容丢弃），详见日志。")
            send_alert(body, getattr(self._cfg, "alert_cmd", ""))
        except Exception:
            logger.exception("整理拿不准的告警发送失败（不影响批处理）")

    # ── insight（归纳层，离线独立线程）──────────────────────────────

    def _kick_insight_thread(self) -> None:
        """batch 结束后投递归纳线程。

        不占 batch 的 processing 锁、不 join、失败只记日志——
        insight 是「锦上添花」，绝不能让它的异常影响任何 turn 的处理状态。
        用非阻塞锁保证同一时刻只有一个归纳线程在跑。
        """
        if not self._insight or self._closing:
            return
        if self._read_paused():
            logger.info("队列消化已暂停，跳过 insight 线程")
            return
        if not self._insight_lock.acquire(blocking=False):
            logger.debug("insight 已在运行，跳过本轮")
            return
        try:
            t = threading.Thread(
                target=self._run_insight_safe, daemon=True, name="memoriae-insight"
            )
            t.start()
        except Exception:
            self._insight_lock.release()
            logger.exception("投递 insight 线程失败（忽略）")

    def _run_insight_safe(self) -> None:
        try:
            if self._closing:
                return
            n = self._insight.maybe_run()
            if n:
                logger.info(f"Insight: 写入/更新 {n} 条")
        except Exception:
            logger.exception("Insight 运行失败（不影响 turn 处理）")
        finally:
            try:
                self._insight_lock.release()
            except RuntimeError:
                pass

    # ── manual submit ───────────────────────────────────────────────

    def submit(self, content: str) -> str:
        """手动提交内容入库。返回给调用者的说明文字（对外 API，保持 str）。"""
        return self.submit_with_status(content)[1]

    def submit_with_status(self, content: str) -> tuple[str, str]:
        """同 submit，但返回 (status, message)。

        status：ok=全部入库 / partial=部分入库（有批次失败）/ failed=一条都没写 /
        rejected=重复提交被拒（本次完全没执行）。
        工具层要靠它把 ok 字段填对——只返回一句话时「⚠️ 部分入库」会被包成
        ok=true，调用方就看不出这是半成品。
        """
        if not self._db.ready or not self._extractor or not self._consolidation:
            return "failed", "白泽未就绪（数据库/抽取器/consolidation 未初始化），无法提交"
        clean = _sanitize(content or "").strip()
        if not clean:
            return "rejected", "提交内容为空，未入库"

        doc_mode = len(clean) >= _DOC_MODE_MIN_CHARS

        # 0. 在途去重：同一份内容正在被处理时，第二次提交直接拒绝。
        #    修复「工具调用超时后后台仍在写库、模型重试就写两遍」的问题：
        #    超时的那次请求仍在跑，重试会撞上这个锁，一个动作都不会执行。
        digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        with self._submit_lock:
            started_at = self._submit_inflight.get(digest)
            if started_at is not None:
                waited = time.monotonic() - started_at
                logger.warning("submit: 相同内容已在处理中（%.0fs），拒绝重复提交", waited)
                return ("rejected",
                        f"同一内容已有一次提交正在处理（已 {waited:.0f} 秒），"
                        f"本次未执行、未写入任何内容。处理完会返回结果，不要重复提交。")
            self._submit_inflight[digest] = time.monotonic()
        try:
            return self._submit_locked(clean, doc_mode)
        finally:
            with self._submit_lock:
                self._submit_inflight.pop(digest, None)

    def _submit_locked(self, clean: str, doc_mode: bool) -> tuple[str, str]:
        """submit 的实际执行体；在途锁由 submit_with_status 持有。

        extractor / consolidation 在这里再取一次局部引用：submit_with_status 已判过
        非空，但拆成两个方法后静态检查跟不过去，局部引用让 null 检查保持有效。
        """
        extractor = self._extractor
        consolidation = self._consolidation
        if extractor is None or consolidation is None:
            return "failed", "白泽未就绪（抽取器/consolidation 未初始化），无法提交"

        # 1. Extract facts（复用批量抽取器，单轮调用）
        try:
            try:
                facts = extractor.batch_extract([(clean, "")], doc_mode=doc_mode)
            except TypeError as e:
                # 只有「不接受 doc_mode 参数」才退化（旧签名抽取器）；其它 TypeError
                # 是抽取器内部错误，照原样抛，绝不重跑一次 LLM。
                if "doc_mode" not in str(e):
                    raise
                logger.warning("submit: extractor 不支持 doc_mode，退回对话提示词")
                facts = extractor.batch_extract([(clean, "")])
        except Exception:
            logger.exception("submit: extraction failed")
            return "failed", "抽取失败（LLM 调用异常），未入库"

        if not facts:
            logger.info(f"submit: no facts extracted from {len(clean)} chars")
            return "failed", "未提取到可入库的事实"

        # 2. 消毒（与 batch_process 相同规则）
        facts = _sanitize_facts(facts)
        if not facts:
            return "failed", "消毒拦截：提取到的事实含敏感内容，未入库"

        # 3. Embed
        texts = [f["t"] for f in facts]
        try:
            embeddings = self._embedding.embed(texts)
        except Exception:
            logger.exception("submit: embedding failed, continuing without vectors")
            embeddings = [None] * len(facts)
        for i, emb in enumerate(embeddings):
            facts[i]["embedding"] = emb

        # 4. Consolidation（创建/更新 observations）——按批切分
        try:
            total, batches, failed = self._consolidate_in_batches(consolidation, facts)
        except ConsolidationUnsure as e:
            # 第一批就整批 unsure：与改造前同语义——整批不写，把原因回给调用者
            logger.warning("submit: 整理拿不准，未写入：%s", e)
            return "failed", f"整理拿不准，未写入：{e}"
        source = "文档" if doc_mode else "对话"
        logger.info(
            "submit: %d facts(%s模式), %d batches, %d actions, failed=%s",
            len(facts), source, batches, total, [b for b, _ in failed])
        return self._submit_report(len(facts), source, batches, total, failed)

    @staticmethod
    def _consolidate_in_batches(consolidation, facts: list[dict]):
        """分批跑 consolidation。返回 (动作总数, 批数, 失败批列表)。

        单批异常（含 ConsolidationUnsure）不吞：记进 failed 继续跑后续批，
        由 submit 的返回语说明「部分入库」。第一批就是 unsure 时沿用原语义——
        整批不写、把原因回给调用者，所以直接抛出去。
        """
        size = _CONSOLIDATE_BATCH_SIZE
        chunks = [facts[i:i + size] for i in range(0, len(facts), size)]
        total = 0
        failed: list[tuple[int, str]] = []
        for idx, chunk in enumerate(chunks, 1):
            try:
                total += consolidation.run(chunk)
            except ConsolidationUnsure as e:
                logger.warning("submit: 第 %d/%d 批整理拿不准，未写入：%s",
                               idx, len(chunks), e)
                if idx == 1:
                    # 第一批就不确定：与改造前一致，整批不写
                    raise
                failed.append((idx, f"整理拿不准（{e}）"))
            except Exception as e:
                logger.exception("submit: 第 %d/%d 批 consolidation 失败", idx, len(chunks))
                failed.append((idx, f"{type(e).__name__}: {e}"))
        return total, len(chunks), failed

    def _submit_report(self, n_facts: int, source: str, n_batches: int,
                       actions: int, failed: list[tuple[int, str]]) -> tuple[str, str]:
        """拼返回语。必须让调用者看出「全入库」和「部分入库」的区别。"""
        if not failed:
            if n_batches == 1:
                return "ok", f"已入库：提取 {n_facts} 条事实（{source}模式），执行 {actions} 个动作"
            return "ok", (f"已入库：提取 {n_facts} 条事实（{source}模式），"
                          f"分 {n_batches} 批处理，共执行 {actions} 个动作")
        detail = "；".join(f"第 {b} 批失败（{why[:80]}）" for b, why in failed)
        logger.error("submit: 部分入库 %d/%d 批失败 — %s", len(failed), n_batches, detail)
        return "partial", (
            f"⚠️ 部分入库：提取 {n_facts} 条事实（{source}模式），"
            f"共 {n_batches} 批，{n_batches - len(failed)} 批成功、执行 {actions} 个动作；"
            f"{detail}。失败的批次未写入，重试会重复写入已成功的部分")


    # ── prefetch ────────────────────────────────────────────────────

    _TRIVIAL_PATTERNS = [
        r'^(好的|嗯|ok|知道了|谢谢|再见|你好|hi|hello)[\s，。,.]*$',
        r'^(好的|ok)[\s，。,.]*(谢谢|再见)[\s，。,.]*$',
    ]

    def prefetch(self, query: str) -> str:
        """Search observations → top-5 → LLM summarize → 1 line."""
        if not self._cfg.enable_prefetch:
            return ""
        import re

        if not self._db.ready or not self._embedding:
            return ""
        if not query or not query.strip():
            return ""

        # Trivial query filter
        for pattern in self._TRIVIAL_PATTERNS:
            if re.match(pattern, query.strip(), re.IGNORECASE):
                return ""

        self._prefetch_turn += 1
        dedup_window = 5

        # Cleanup stale entries
        stale = [k for k, t in self._recently_injected.items()
                 if self._prefetch_turn - t > dedup_window]
        for k in stale:
            del self._recently_injected[k]

        # 主路：searcher 的 RRF 融合（语义 + 关键词 + 图谱 + insight 统一排序）
        # 不能按来源顺序拼接——语义路先占满 limit 条，图谱/insight 永远进不来。
        query_embedding = self._embedding.embed_one(query)
        limit = int(getattr(self._cfg, "prefetch_limit", 3) or 3)

        merged = []
        seen = set()
        if self._searcher:
            try:
                for r in self._searcher.search_with_vector(
                    query, query_embedding, top_k=max(limit * 3, 10)
                ):
                    src = r.get("source") or "obs"
                    key = f"{src}:{r['id']}"
                    if key in seen:
                        continue
                    seen.add(key)
                    merged.append({"id": r["id"], "content": r["content"], "source": src})
            except Exception:
                logger.exception("prefetch 多路检索失败，回退纯语义")

        # 回退：searcher 未初始化或返回空
        if not merged:
            rows = self._db.execute(
                """SELECT id, content, (embedding <=> %s::vector) AS distance
                   FROM kb_observations
                   WHERE embedding IS NOT NULL
                   ORDER BY distance
                   LIMIT %s""",
                (query_embedding, limit),
            )
            threshold = self._cfg.prefetch_distance_threshold
            for r in rows:
                if r["distance"] is None or r["distance"] >= threshold:
                    continue
                key = f"obs:{r['id']}"
                if key in seen:
                    continue
                seen.add(key)
                merged.append({"id": r["id"], "content": r["content"], "source": "obs"})

        # 3) 去重窗口过滤：先挡掉最近几轮注入过的，再交给 MMR。
        #    顺序不能反——先 MMR 截到 limit 条再被窗口挡掉 1 条就只剩 2 条。
        deduped = []
        for m in merged:
            key = f"{m['source']}:{m['id']}"
            if key in self._recently_injected:
                continue
            deduped.append(m)

        # 4) MMR 去重重排：在剩余候选里挑多样化的 limit 条
        cfg = self._cfg
        if getattr(cfg, "mmr_enabled", True) and len(deduped) > limit:
            try:
                deduped = mmr_select(
                    deduped,
                    limit=limit,
                    lambda_mult=getattr(cfg, "mmr_lambda", 0.65),
                    token_sets=(
                        self._lexical_index.token_set
                        if self._lexical_index is not None else None
                    ),
                )
            except Exception:
                logger.exception("MMR 重排失败，退回按 RRF 顺序取前 limit 条")

        fresh = deduped[:limit]

        if not fresh:
            return ""

        # Record as injected
        for m in fresh:
            key = f"{m['source']}:{m['id']}"
            self._recently_injected[key] = self._prefetch_turn

        # LLM summarize to 1 line, or return raw
        if self._cfg.prefetch_summarize:
            recent_context = self._recent_turns_context(limit=3, current_query=query)
            result = self._summarize_prefetch(query, fresh, recent_context)
        else:
            lines = [f"- {o['content']}" for o in fresh]
            result = "\n".join(lines)
            max_chars = self._cfg.prefetch_max_chars
            if len(result) > max_chars:
                result = result[:max_chars - 3] + "…"

        # Log injection to kb_injection_log
        if result:
            self._log_injection(query, fresh, result)

        return result

    def _log_injection(self, query: str, observations: list[dict], result: str) -> None:
        """Record a prefetch injection to kb_injection_log."""
        try:
            obs_ids = ",".join(f"{r.get('source', 'obs')}:{r['id']}" for r in observations)
            self._db.execute(
                "INSERT INTO kb_injection_log (query, obs_count, obs_ids, injected_content) "
                "VALUES (%s, %s, %s, %s)",
                (query[:300], len(observations), obs_ids, result[:500]),
            )
        except Exception:
            logger.exception("Failed to log injection, skipping")

    def _recent_turns_context(self, limit: int = 3, max_chars: int = 400,
                              current_query: str = "") -> str:
        """最近 N 轮对话（用户问题+助手回答），作为 prefetch 过滤 LLM 的语境。

        prefetch 在 sync_turn 之前执行，表里最新一行即上一轮，天然不含当前轮。
        防御：若最新一行 user_content 恰好等于当前 query（时序竞争），跳过它。
        任何失败都返回 ""，不阻塞 prefetch 主流程。
        """
        try:
            rows = self._db.execute(
                "SELECT user_content, assistant_content FROM memoriae_session_turns "
                "ORDER BY id DESC LIMIT %s",
                (limit + 1,),
            )
        except Exception:
            logger.exception("Failed to load recent turns for prefetch context")
            return ""
        if not rows:
            return ""
        current_query = (current_query or "").strip()
        if current_query and (rows[0].get("user_content") or "").strip() == current_query:
            rows = rows[1:]
        rows = rows[:limit]
        blocks = []
        for r in reversed(rows):  # 时间正序：旧 → 新
            u = (r.get("user_content") or "").strip()
            a = (r.get("assistant_content") or "").strip()
            if not u and not a:
                continue
            blocks.append(f"用户：{u[:max_chars]}\n助手：{a[:max_chars]}")
        return "\n\n".join(blocks)

    def _summarize_prefetch(self, query: str, observations: list[dict],
                            recent_context: str = "") -> str:
        """Ask LLM to synthesize observations into 1 concise answer line."""
        # Lazy-load prompt
        if not self._prefetch_summarize_prompt:
            try:
                self._prefetch_summarize_prompt = open(_PREFETCH_SUMMARIZE_PATH, encoding="utf-8").read()
            except Exception:
                logger.exception("Failed to load prefetch summarization prompt")
                return ""

        obs_lines = []
        for i, o in enumerate(observations, 1):
            obs_lines.append(f"{i}. {o['content']}")
        obs_text = "\n".join(obs_lines)

        prompt = (
            self._prefetch_summarize_prompt
            .replace("{query}", query)
            .replace("{observations}", obs_text)
            .replace("{recent_context}",
                     recent_context if recent_context else "（无历史，这是新一轮对话的开始）")
        )

        try:
            result = chat_text(
                self._llm_spec, self._cfg.extraction_model,
                [{"role": "user", "content": prompt}],
                max_tokens=393216,
                reasoning_effort=getattr(self._cfg, "reasoning_effort", "high"),
                # prefetch 有 8 秒硬预算：单次 7 秒封顶，且不重试（默认 3 次会把预算撑爆）
                idle_timeout=6.0, total_timeout=7.0, retries=1,
            ).strip()
            if result == "无":
                return ""
            return result
        except Exception:
            logger.exception("Prefetch summarization failed")
            # Fallback: return raw observation list
            lines = [f"- {o['content']}" for o in observations]
            result = "\n".join(lines)
            max_chars = self._cfg.prefetch_max_chars
            if len(result) > max_chars:
                result = result[:max_chars - 3] + "…"
            return result

    # ── kb_query ────────────────────────────────────────────────────

    def kb_query(self, query: str, time_range: str = "all", entity_type: str = "") -> str:
        """Multi-strategy search over knowledge base.

        query 留空时按类型列清单：不给类型列所有类型及数量，给了就列该类型下的实体。
        """
        query = (query or "").strip()
        entity_type = (entity_type or "").strip()

        if not query:
            return self._list_entities(entity_type)

        if not self._searcher:
            return "搜索功能未初始化。"
        results = self._searcher.search(query, time_range, entity_type=entity_type or None)
        if not results:
            return (f"未找到相关信息（类型 {entity_type}）。" if entity_type
                    else "未找到相关信息。")
        lines = [f"知识库搜索结果（{len(results)} 条）："]
        for i, r in enumerate(results):
            topic_tag = f"[{r.get('topic', '')}] " if r.get('topic') else ""
            src_tag = f" ({r.get('source', '')})" if r.get('source') else ""
            lines.append(f"{i + 1}. {topic_tag}{r['content']}{src_tag}")
        return "\n".join(lines)

    def _list_entities(self, entity_type: str = "") -> str:
        """列类型清单，或某类型下的实体名。"""
        try:
            if entity_type:
                rows = self._db.execute(
                    """SELECT name FROM kb_entities
                       WHERE bank_id = 'default' AND entity_type = %s AND deleted_at IS NULL
                       ORDER BY updated_at DESC LIMIT 50""",
                    (entity_type,),
                )
                if not rows:
                    return f"没有类型为 {entity_type} 的实体。"
                return (f"{entity_type}（{len(rows)} 个）：\n"
                        + "\n".join(f"- {r['name']}" for r in rows))
            rows = self._db.execute(
                """SELECT entity_type, count(*) AS n FROM kb_entities
                   WHERE bank_id = 'default' AND deleted_at IS NULL
                     AND entity_type IS NOT NULL AND entity_type <> ''
                   GROUP BY 1 ORDER BY n DESC"""
            )
            if not rows:
                return "库里还没有实体。"
            total = sum(r["n"] for r in rows)
            return (f"实体类型（共 {total} 个）：\n"
                    + "\n".join(f"- {r['entity_type']}：{r['n']}" for r in rows))
        except Exception:
            logger.exception("列实体清单失败")
            return "列清单失败，详见日志。"

    # ── diagnostics ─────────────────────────────────────────────────

    def pending_turns_count(self) -> int:
        try:
            rows = self._db.execute(
                "SELECT COUNT(*) AS cnt FROM memoriae_session_turns WHERE processed = FALSE"
            )
            return rows[0]["cnt"] if rows else 0
        except Exception:
            return -1

    # ── cleanup ─────────────────────────────────────────────────────

    def shutdown(self):
        self._closing = True  # 阻止 batch 末尾再投递新的 insight 线程
        with self._batch_lock:
            if self._batch_thread and self._batch_thread.is_alive():
                self._batch_thread.join(timeout=30)
                if self._batch_thread.is_alive():
                    # 整理一批要几十分钟（多轮工具循环），等不到就强关连接池会让正在跑的批失败、
                    # 批锁卡 30 分钟。改由批线程自己收尾时关闭。
                    logger.warning("批处理仍在运行，推迟关闭数据库连接（由批线程收尾时关闭）")
                    self._defer_db_close = True
                    return
        if self._db:
            self._db.close()
