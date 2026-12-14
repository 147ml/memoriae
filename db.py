"""Memoriae database layer — connection pool + schema management.

Optional transaction scope: add an optional transaction scope.
Existing execute()/execute_many()/execute_script() keep their exact old
behaviour (one statement, auto-commit, return connection to pool). New code
that needs atomicity wraps its writes in `with db.transaction():` — inside
that scope all execute* calls share one connection and one transaction,
committed on clean exit and rolled back on exception.
"""

import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from uuid import uuid4

import psycopg2
import psycopg2.extras
from psycopg2 import pool

logger = logging.getLogger(__name__)

_SCHEMA_SQL_PATH = os.path.join(os.path.dirname(__file__), "queries", "schema.sql")

# 本进程启动时刻。用于区分「本进程持的锁」和「上个进程遗留的锁」——
# 模块导入时间即进程启动时间，早于它的 started_at 一定不是本进程写的。
_PROCESS_STARTED_AT = datetime.now(timezone.utc)


class _TxState:
    """Per-thread state of an active transaction scope."""

    __slots__ = ("conn",)

    def __init__(self, conn):
        self.conn = conn


# Thread/task-local: only the thread that opened the scope sees it.
# A different thread (e.g. the insight daemon) is unaffected and keeps
# using the ordinary auto-commit path.
_active_tx: ContextVar[_TxState | None] = ContextVar("memoriae_active_tx", default=None)


class MemoriaeDB:
    """PostgreSQL connection pool for the Memoriae knowledge base."""

    def __init__(self, dsn: str, minconn: int = 1, maxconn: int = 3, connect_timeout: int = 5):
        self._dsn = dsn
        self._minconn = minconn
        self._maxconn = maxconn
        self._connect_timeout = connect_timeout
        self._pool: pool.ThreadedConnectionPool | None = None
        # shutdown 之后禁止 lazy 重建：否则还在跑的 insight 线程会把刚关掉的池
        # 悄悄重新建出来继续用，连接泄漏且掩盖关停问题。
        self._closed = False

    # ── pool lifecycle ──────────────────────────────────────────────

    @property
    def pool(self) -> pool.ThreadedConnectionPool:
        """Lazy-init connection pool. Call after initialization."""
        if self._closed:
            raise RuntimeError("MemoriaeDB 已关闭，不再提供连接")
        if self._pool is None:
            self._pool = pool.ThreadedConnectionPool(
                self._minconn, self._maxconn, self._dsn,
                connect_timeout=self._connect_timeout,
            )
        return self._pool

    @property
    def ready(self) -> bool:
        """True if DB connection has been established successfully."""
        try:
            return (not self._closed) and self._pool is not None and not self._pool.closed
        except Exception:
            return False

    @contextmanager
    def _connection(self):
        """Borrow a connection, yield it, return it. On error, close bad connection."""
        conn = None
        try:
            conn = self.pool.getconn()
            yield conn
        except Exception:
            if conn:
                self.pool.putconn(conn, close=True)
            raise
        else:
            self.pool.putconn(conn)

    # ── startup self-heal ───────────────────────────────────────────

    def clear_stale_lock_from_previous_process(self) -> bool:
        """清掉上个进程遗留的批锁，返回是否真的清了。

        背景：gateway 退出只给记忆插件约 5 秒，正在跑的批被硬切时
        ``batch_process`` 的 finally 来不及执行，``kb_batch_state.processing``
        会留在 TRUE。原生 stale 清理要 30 分钟，这期间新批全被挡在门外。

        判据：``processing = TRUE`` 且 ``started_at < 本进程启动时间``。
        本进程启动之前不可能由本进程持锁，所以必然是遗留——不用猜、也不会误清
        本进程正常持有的锁。
        """
        try:
            rows = self.execute(
                "SELECT processing, started_at FROM kb_batch_state WHERE id = 1")
        except Exception:
            logger.debug("读 kb_batch_state 失败，跳过遗留锁检查", exc_info=True)
            return False
        if not rows:
            return False
        row = rows[0]
        started = row.get("started_at")
        if not row.get("processing") or started is None:
            return False
        if started >= _PROCESS_STARTED_AT:
            return False          # 本进程自己持的锁，不动
        try:
            self.execute("UPDATE kb_batch_state SET processing = FALSE WHERE id = 1")
        except Exception:
            logger.exception("清理遗留批锁失败")
            return False
        logger.warning(
            "已清理上个进程遗留的批锁（started_at=%s，本进程启动于 %s）",
            started, _PROCESS_STARTED_AT,
        )
        return True

    # ── transaction scope (opt-in) ──────────────────────────────────

    @property
    def in_transaction(self) -> bool:
        """当前线程是否在 transaction() 作用域内。

        写路径要按「在事务里 / 自动提交」分治时用它判断：事务里必须靠
        savepoint() 兜住单条失败，自动提交下 savepoint() 会直接 RuntimeError。
        """
        return _active_tx.get() is not None

    @contextmanager
    def transaction(self):
        """Group multiple execute* calls into ONE atomic transaction.

        Usage (new code only)::

            with db.transaction():
                db.execute("INSERT ...")
                db.execute("INSERT ...")   # both share one connection

        Clean exit -> commit; any exception -> rollback; the connection is
        always returned to the pool afterwards. Nested scopes are rejected
        (one active scope per thread) to avoid silently swallowing an inner
        commit. Outside a scope, execute* keeps its original auto-commit
        behaviour — zero change to the existing 41 call sites.

        Note: do NOT put long-running work (LLM calls, network) inside the
        scope; the pooled connection is held exclusively until it exits.
        """
        if _active_tx.get() is not None:
            raise RuntimeError("MemoriaeDB.transaction() does not support nesting")
        conn = self.pool.getconn()
        token = _active_tx.set(_TxState(conn))
        ok = False
        try:
            yield self
            # 提交前确认连接没停在 aborted 态：PG 在 aborted 事务上执行 COMMIT
            # 实际做的是 ROLLBACK，不检查就会「静默丢整批还以为成功」。
            status = conn.get_transaction_status()
            if status == psycopg2.extensions.TRANSACTION_STATUS_INERROR:
                raise RuntimeError(
                    "事务处于 aborted 状态（前面有语句失败但被吞了），拒绝提交")
            conn.commit()
            ok = True
        except Exception:
            try:
                conn.rollback()
            except Exception:
                logger.exception("Failed to rollback transaction")
            raise
        finally:
            _active_tx.reset(token)
            # 异常退出的连接状态不可信（可能已断），直接丢弃而不是还池，
            # 否则下一批会拿到死连接报 "connection already closed"。
            self.pool.putconn(conn, close=not ok)

    @contextmanager
    def savepoint(self, name: str | None = None):
        """在 transaction() 内开一个 SAVEPOINT：单条动作失败不拖垮整批。

        用法::

            with db.transaction():
                for action in actions:
                    try:
                        with db.savepoint():
                            apply(action)
                    except DeterministicError:
                        deadletter(action)      # 本段已回滚，事务继续

        语义：
          * 正常退出 → RELEASE（改动并入外层事务）
          * 抛异常   → ROLLBACK TO + RELEASE（只撤销本段），**异常继续向外传播**
            —— 要「吞掉继续」由调用方 catch，要「整批失败」就不 catch。
            「瞬时错误冒泡 / 确定性错误继续」的分治交给调用方，工具层不猜。

        必须在 transaction() 内调用：PG 的 SAVEPOINT 只在事务块内有效，
        自动提交模式下会被直接拒绝。
        """
        tx = _active_tx.get()
        if tx is None:
            raise RuntimeError("savepoint() 必须在 transaction() 作用域内使用")
        if name is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,40}", name):
            raise ValueError("savepoint 名字只允许字母数字下划线，且不超过 41 字符")
        sp = "sp_" + (name or uuid4().hex[:12])
        conn = tx.conn
        with conn.cursor() as cur:
            cur.execute("SAVEPOINT %s" % sp)
        try:
            yield
        except Exception:
            with conn.cursor() as cur:
                cur.execute("ROLLBACK TO SAVEPOINT %s" % sp)
                cur.execute("RELEASE SAVEPOINT %s" % sp)
            raise
        else:
            with conn.cursor() as cur:
                cur.execute("RELEASE SAVEPOINT %s" % sp)

    def _conn_context(self):
        """Return a context manager yielding (conn, in_transaction).

        Outside a transaction: borrow/return via the pool (old behaviour).
        Inside a transaction: reuse the scope's connection, do not return it.
        """
        tx = _active_tx.get()
        if tx is not None:
            # Reuse the transaction's connection; caller must not commit.
            @contextmanager
            def _in_tx():
                yield tx.conn, True
            return _in_tx()

        @contextmanager
        def _standalone():
            conn = self.pool.getconn()
            try:
                yield conn, False
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                self.pool.putconn(conn, close=True)
                raise
            else:
                self.pool.putconn(conn)
        return _standalone()

    def _execute_on(self, sql, params, many=False, script=False, real_dict=True):
        """Shared SQL runner. Commits only when NOT inside a transaction."""
        with self._conn_context() as (conn, in_tx):
            cur_factory = psycopg2.extras.RealDictCursor if real_dict else None
            with conn.cursor(cursor_factory=cur_factory) as cur:
                if script:
                    cur.execute(sql)
                elif many:
                    for p in (params or []):
                        cur.execute(sql, p)
                elif params is not None:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                result = []
                if cur.description:
                    result = [dict(row) for row in cur.fetchall()]
                if not in_tx:
                    conn.commit()
                return result

    # ── execution ───────────────────────────────────────────────────

    def execute(self, sql: str, params=None) -> list[dict]:
        """Execute SQL and return list of dicts.

        Auto-commits outside a transaction scope; joins the active
        transaction when called inside `with db.transaction():`.
        """
        return self._execute_on(sql, params)

    def execute_many(self, sql: str, params_list: list[tuple]) -> None:
        """Batch-execute the same SQL with different params."""
        self._execute_on(sql, params_list, many=True, real_dict=False)

    def execute_script(self, sql: str) -> None:
        """Run a multi-statement SQL script."""
        self._execute_on(sql, None, script=True, real_dict=False)

    # ── schema & extensions ─────────────────────────────────────────

    def ensure_vector_extension(self) -> bool:
        """Install pgvector extension. Returns True on success (or already installed)."""
        try:
            self.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            return True
        except Exception as e:
            logger.warning(f"pgvector extension not available: {e}")
            return False

    def ensure_pg_trgm_extension(self) -> bool:
        """Install pg_trgm extension. Returns True on success."""
        try:
            self.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
            return True
        except Exception as e:
            logger.warning(f"pg_trgm extension not available: {e}")
            return False

    def ensure_schema(self) -> None:
        """Run schema.sql to create all tables (idempotent — IF NOT EXISTS)."""
        if not os.path.exists(_SCHEMA_SQL_PATH):
            raise FileNotFoundError(f"Schema file not found: {_SCHEMA_SQL_PATH}")
        with open(_SCHEMA_SQL_PATH, encoding="utf-8") as f:
            sql = f.read()
        self.execute_script(sql)
        logger.info("Memoriae schema applied (10 tables)")

    # ── cleanup ─────────────────────────────────────────────────────

    def close(self) -> None:
        """Close all pool connections. 之后 pool 不再懒重建。"""
        self._closed = True
        if self._pool and not self._pool.closed:
            self._pool.closeall()
        self._pool = None
