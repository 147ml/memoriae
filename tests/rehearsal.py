# -*- coding: utf-8 -*-
"""现有数据演练：把真实数据复制到临时 schema，在里面完整跑三步。

完全不写 public：
  1. 只读现有库，把 6 张基础表的结构与数据复制到 tmp_rehearsal；
  2. 在副本里跑 schema_fold.sql + migrate_fold.sql（相当于生产迁移）；
  3. 跑裁决器（写 decision）；
  4. 跑 cleanup（真合并，不是 dry-run）——合并只发生在副本里。

最后打印：合并了几组、哪些实体、关系/引用的变化、备份文件位置。
跑完可用 --keep 保留副本 schema 供人工检查，默认清理。
"""
import argparse
import os
import sys
import tempfile

import psycopg2
import psycopg2.extras

# jsonb 列读出来是 dict，写回去要能适配；vector 列按文本写
psycopg2.extras.register_default_json(globally=True)
psycopg2.extras.register_default_jsonb(globally=True)
psycopg2.extras.register_uuid()
# jsonb / vector 列在 clone_public 里逐个包装（全局注册 dict→Json 会把
# jsonb 数组值误判成 text[]）

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import adjudicate as AD  # noqa: E402
import cleanup as CL  # noqa: E402

SCHEMA = "tmp_rehearsal"
from config import get_dsn_dict  # noqa: E402

PUBLIC = get_dsn_dict()


def dsn_with_schema(schema=None):
    """psycopg2.connect(**d) 认 options 参数，比 monkeypatch connect 干净。"""
    d = dict(PUBLIC)
    if schema:
        d["options"] = "-csearch_path=%s,public" % schema
    return d


BASE_TABLES = ["kb_banks", "kb_entities", "kb_relations", "kb_observations",
               "kb_insights", "kb_batch_state"]


def clone_public(cur_src, cur_dst) -> dict:
    """把生产表结构与数据复制到当前 schema（dst 已 SET search_path）。"""
    stats = {}
    for t in BASE_TABLES:
        cur_src.execute("""SELECT column_name, data_type, udt_name, is_nullable,
                                  column_default
                           FROM information_schema.columns
                           WHERE table_schema='public' AND table_name=%s
                           ORDER BY ordinal_position""", (t,))
        cols = cur_src.fetchall()
        if not cols:
            continue
        defs = []
        for name, dtype, udt, nullable, default in cols:
            if udt == "vector":
                typ = "vector(768)"
            elif udt.startswith("_"):
                typ = udt[1:] + "[]"
            else:
                typ = dtype if dtype != "ARRAY" else udt[1:] + "[]"
            d = "%s %s" % (name, typ)
            if default:
                d += " DEFAULT %s" % default
            if nullable == "NO":
                d += " NOT NULL"
            defs.append(d)
        cur_dst.execute("CREATE TABLE %s (%s)" % (t, ", ".join(defs)))
        col_names = ", ".join(c[0] for c in cols)
        cur_src.execute("SELECT %s FROM public.%s" % (col_names, t))
        rows = cur_src.fetchall()
        # 按列类型逐个包装：jsonb 用 Json()，vector 用文本
        json_idx = [i for i, c in enumerate(cols) if c[2] == "jsonb"]
        vec_idx = [i for i, c in enumerate(cols) if c[2] == "vector"]

        def _prep(row):
            out = list(row)
            for i in json_idx:
                if out[i] is not None:
                    out[i] = psycopg2.extras.Json(out[i])
            for i in vec_idx:
                if out[i] is not None:
                    out[i] = str(out[i])
            return tuple(out)

        if json_idx or vec_idx:
            rows = [_prep(r) for r in rows]
        # 复制主键与唯一约束 —— 少了它们，后面建 FK（alias → entities）
        # 和 ON CONFLICT 都会失败
        cur_src.execute(
            """SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint
               WHERE conrelid = 'public.%s'::regclass AND contype IN ('p','u')""" % t)
        for cname, cdef in cur_src.fetchall():
            cur_dst.execute("ALTER TABLE %s ADD CONSTRAINT %s %s" % (t, cname, cdef))
        if rows:
            ph = ", ".join(["%s"] * len(cols))
            psycopg2.extras.execute_batch(
                cur_dst, "INSERT INTO %s (%s) VALUES (%s)" % (t, col_names, ph), rows)
        stats[t] = len(rows)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="跑完保留副本 schema")
    args = ap.parse_args()

    src = psycopg2.connect(**PUBLIC)
    src.set_session(readonly=True)
    cur_src = src.cursor()

    admin = psycopg2.connect(**PUBLIC)
    admin.autocommit = True
    with admin.cursor() as ac:
        ac.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
        ac.execute("CREATE SCHEMA %s" % SCHEMA)
    admin.close()

    dst = psycopg2.connect(**PUBLIC)
    dst.autocommit = False
    cur_dst = dst.cursor()
    cur_dst.execute("SET search_path = %s, public" % SCHEMA)

    print("== 1. 复制现有数据到 %s（只读源）==" % SCHEMA)
    stats = clone_public(cur_src, cur_dst)
    dst.commit()
    for t, n in stats.items():
        print("   %-18s %d 行" % (t, n))

    print("\n== 2. 在副本里执行迁移 ==")
    queries = os.path.join(ROOT, "queries")
    with open(os.path.join(queries, "schema_fold.sql"), encoding="utf-8") as fh:
        cur_dst.execute(fh.read())
    with open(os.path.join(queries, "migrate_fold.sql"), encoding="utf-8") as fh:
        cur_dst.execute(fh.read())
    # 副本里把锁置空：生产中可能有批正在跑，但演练必须能拿到锁
    cur_dst.execute("UPDATE kb_batch_state SET processing = FALSE WHERE id = 1")
    dst.commit()
    print("   15 张 fold 表 + 3 列 + 2 索引 已建（锁已置空）")

    # 让两个脚本都指向副本（psycopg2.connect(**DSN) 认 options 参数）
    orig_ad, orig_cl, orig_backup = AD.DSN, CL.DSN, CL.BACKUP_DIR
    AD.DSN = dsn_with_schema(SCHEMA)
    CL.DSN = dsn_with_schema(SCHEMA)
    CL.BACKUP_DIR = os.path.join(tempfile.gettempdir(), "fold_rehearsal_backup")
    orig_argv = sys.argv[:]
    sys.argv = ["adjudicate.py", "--execute"]
    try:
        print("\n== 3. 裁决器（写 decision）==")
        try:
            AD.main()
        except SystemExit:
            pass

        print("\n== 4. 合并（真合并，只在副本里）==")
        rc = CL.run(execute=True)
    finally:
        AD.DSN, CL.DSN, CL.BACKUP_DIR = orig_ad, orig_cl, orig_backup
        sys.argv = orig_argv

    # 汇总
    cur_dst.execute("SELECT count(*) FROM kb_entities WHERE deleted_at IS NULL")
    alive = cur_dst.fetchone()[0]
    cur_dst.execute("SELECT count(*) FROM kb_entities WHERE deleted_at IS NOT NULL")
    dead = cur_dst.fetchone()[0]
    cur_dst.execute("SELECT count(*) FROM kb_relations")
    rels = cur_dst.fetchone()[0]
    cur_dst.execute("SELECT count(*) FROM kb_observations")
    obs = cur_dst.fetchone()[0]
    cur_dst.execute("SELECT count(*) FROM kb_fold_merge_log")
    merges = cur_dst.fetchone()[0]
    cur_dst.execute("SELECT count(*) FROM kb_entity_alias")
    aliases = cur_dst.fetchone()[0]

    print("\n==== 演练结果（副本内）====")
    print("存活实体: %d（原 %d）" % (alive, stats.get("kb_entities", 0)))
    print("已软删: %d" % dead)
    print("关系: %d（原 %d）" % (rels, stats.get("kb_relations", 0)))
    print("观察: %d（原 %d）" % (obs, stats.get("kb_observations", 0)))
    print("merge_log: %d 条，alias: %d 条" % (merges, aliases))
    print("cleanup 返回码: %d（0=正常）" % rc)

    cur_src.close()
    src.close()
    cur_dst.close()
    dst.close()

    if args.keep:
        print("\n副本 schema %s 已保留，可自行查询。" % SCHEMA)
    else:
        conn = psycopg2.connect(**PUBLIC)
        conn.autocommit = True
        with conn.cursor() as c:
            c.execute("DROP SCHEMA IF EXISTS %s CASCADE" % SCHEMA)
        conn.close()
        print("\n副本 schema 已清理。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
