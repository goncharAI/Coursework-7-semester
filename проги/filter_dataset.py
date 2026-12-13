"""ETL, шаг 2: очистка и фильтрация сообщений/пользователей.

Читает нормализованную базу из parse_dataset.py и формирует Parquet-файлы:

    data/filtered/messages_clean.parquet   все валидные сообщения (без сервисных)
    data/filtered/chats.parquet            агрегаты по чатам
    data/filtered/users.parquet            профили пользователей + флаги качества
    data/filtered/messages_kept.parquet    сообщения только "оставленных" пользователей
    data/filtered/messages_for_ner.parquet непустые уникальные тексты для Natasha
    data/filtered/summary.json             сводка по фильтрации и параметрам

Исходная таблица messages не изменяется: вся работа идёт во временных таблицах.

Примеры:
    python filter_dataset.py
    python filter_dataset.py --min-messages 20 --bot-filter drop
    python filter_dataset.py --output-dir data/filtered_v2 --keep-service
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "telegram.db"
DEFAULT_OUT = PROJECT_ROOT / "data" / "filtered"

HOUR_COLS = [f"h{h:02d}" for h in range(24)]

# Короткие служебные сообщения Telegram. Фильтр применяется только к текстам
# длиной не более SERVICE_MAX_CHARS, чтобы не вырезать обычные разговоры.
SERVICE_MAX_CHARS = 200
SERVICE_PATTERNS = [
    r"joined the (?:group|channel|chat)",
    r"left the (?:group|channel|chat)",
    r"was removed from the (?:group|channel|chat)",
    r"(?:pinned|unpinned) a message",
    r"changed the (?:group|channel) (?:name|photo|title|description)",
    r"created the (?:group|channel)",
    r"deleted a message",
    r"messages were deleted",
    r"was promoted to",
    r"was demoted",
    r"вступил[а]? в (?:группу|чат|канал)",
    r"покинул[а]? (?:группу|чат|канал)",
    r"удалил[а]? (?:сообщение|чат|канал|группу)",
    r"закрепил[а]? (?:сообщение|опрос)",
    r"открепил[а]? (?:сообщение|опрос)",
    r"изменил[а]? (?:название|фото|описание)",
    r"создал[а]? (?:группу|чат|канал)",
    r"присоединил(?:ся|ась) к (?:группе|чату|каналу)",
    r"был[а]? добавлен[а]?",
    r"исключил[а]?",
    r"повысил[а]?",
    r"понизил[а]?",
]
SERVICE_RE = re.compile("|".join(f"(?:{p})" for p in SERVICE_PATTERNS), re.IGNORECASE)


def parse_date(value: str) -> int:
    dt = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def sqlite_regexp(pattern: str, value: str | None) -> int:
    if not value:
        return 0
    return int(bool(re.search(pattern, value, re.IGNORECASE)))


def export_query(
    conn: sqlite3.Connection,
    sql: str,
    path: Path,
    *,
    params: tuple = (),
    chunk_size: int = 200_000,
    compression: str = "zstd",
) -> int:
    """Потоково выгружает результат SQL в Parquet и возвращает число строк."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    writer: pq.ParquetWriter | None = None
    rows = 0
    try:
        for chunk in pd.read_sql_query(sql, conn, params=params, chunksize=chunk_size):
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(str(tmp), table.schema, compression=compression)
            writer.write_table(table)
            rows += len(chunk)
        if writer is not None:
            writer.close()
            writer = None
        else:
            empty = pd.read_sql_query(sql, conn, params=params)
            empty.to_parquet(tmp, index=False, compression=compression)
        tmp.replace(path)
    finally:
        if writer is not None:
            writer.close()
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return rows


def build_messages_clean(
    conn: sqlite3.Connection,
    *,
    min_ts: int,
    max_ts: int,
    keep_service: bool,
    min_chat_messages: int,
) -> dict[str, int]:
    """Создаёт temp-таблицу с валидными сообщениями и считает отброшенное."""
    conn.execute("DROP TABLE IF EXISTS temp.messages_clean")
    service_clause = ""
    params: list = [min_ts, max_ts]
    if not keep_service:
        service_clause = "AND NOT (text_chars <= ? AND text_clean REGEXP ?)"
        params += [SERVICE_MAX_CHARS, SERVICE_RE.pattern]

    conn.execute(
        f"""
        CREATE TEMP TABLE messages_clean AS
        SELECT *
        FROM messages
        WHERE user_id > 0
          AND message_id > 0
          AND date_ts BETWEEN ? AND ?
          {service_clause}
        """,
        params,
    )
    conn.execute("CREATE INDEX idx_mc_user ON messages_clean(user_id)")
    conn.execute("CREATE INDEX idx_mc_chat ON messages_clean(chat_id)")

    n_source = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    n_service = 0
    if not keep_service:
        n_service = conn.execute(
            """
            SELECT COUNT(*) FROM messages
            WHERE user_id > 0 AND message_id > 0
              AND date_ts BETWEEN ? AND ?
              AND text_chars <= ? AND text_clean REGEXP ?
            """,
            (min_ts, max_ts, SERVICE_MAX_CHARS, SERVICE_RE.pattern),
        ).fetchone()[0]

    n_small_chat_messages = 0
    n_small_chat_groups = 0
    if min_chat_messages > 0:
        n_small_chat_groups, n_small_chat_messages = conn.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(cnt), 0)
            FROM (
                SELECT chat_id, COUNT(*) AS cnt
                FROM messages_clean
                GROUP BY chat_id
                HAVING cnt < ?
            )
            """,
            (min_chat_messages,),
        ).fetchone()
        conn.execute(
            """
            DELETE FROM messages_clean
            WHERE chat_id IN (
                SELECT chat_id FROM messages_clean
                GROUP BY chat_id HAVING COUNT(*) < ?
            )
            """,
            (min_chat_messages,),
        )

    n_clean = conn.execute("SELECT COUNT(*) FROM messages_clean").fetchone()[0]
    return {
        "source": n_source,
        "service": n_service,
        "small_chats": n_small_chat_messages,
        "small_chat_groups": n_small_chat_groups,
        "clean": n_clean,
    }


def build_user_stats(conn: sqlite3.Connection) -> pd.DataFrame:
    hour_select = ",\n".join(
        "SUM(CASE WHEN CAST(strftime('%H', date_ts, 'unixepoch') AS INTEGER) = "
        f"{h} THEN 1 ELSE 0 END) AS h{h:02d}"
        for h in range(24)
    )
    sql = f"""
        SELECT
            user_id,
            COUNT(*) AS n_messages,
            COUNT(DISTINCT chat_id) AS n_chats,
            COUNT(DISTINCT date(date_ts, 'unixepoch')) AS active_days,
            MIN(date_ts) AS first_ts,
            MAX(date_ts) AS last_ts,
            SUM(CASE WHEN text_clean <> '' THEN 1 ELSE 0 END) AS n_text_messages,
            SUM(has_url) AS n_url,
            SUM(has_mention) AS n_mention,
            SUM(has_hashtag) AS n_hashtag,
            AVG(text_chars) AS avg_chars,
            SUM(CASE WHEN text_clean <> '' THEN text_chars ELSE 0 END) * 1.0
                / NULLIF(SUM(CASE WHEN text_clean <> '' THEN 1 ELSE 0 END), 0)
                AS avg_text_chars,
            COUNT(DISTINCT CASE WHEN text_clean <> ''
                                THEN substr(text_clean, 1, 120) END)
                AS n_unique_texts_approx,
            SUM(CASE WHEN CAST(strftime('%w', date_ts, 'unixepoch') AS INTEGER)
                          IN (0, 6) THEN 1 ELSE 0 END) AS n_weekend,
            SUM(CASE WHEN CAST(strftime('%w', date_ts, 'unixepoch') AS INTEGER)
                          NOT IN (0, 6)
                      AND CAST(strftime('%H', date_ts, 'unixepoch') AS INTEGER)
                          BETWEEN 9 AND 17 THEN 1 ELSE 0 END) AS n_weekday_work,
            {hour_select}
        FROM messages_clean
        GROUP BY user_id
    """
    df = pd.read_sql_query(sql, conn)

    df["url_ratio"] = df["n_url"] / df["n_messages"].clip(lower=1)
    df["unique_text_ratio"] = (
        df["n_unique_texts_approx"] / df["n_text_messages"].clip(lower=1)
    )
    span_days = ((df["last_ts"] - df["first_ts"]) / 86_400 + 1).clip(lower=1)
    df["avg_msgs_per_day"] = df["n_messages"] / span_days
    df["active_day_ratio"] = (df["active_days"] / span_days).clip(upper=1)

    df["night_share"] = df[HOUR_COLS[:6]].sum(axis=1) / df["n_messages"].clip(lower=1)
    df["evening_share"] = df[HOUR_COLS[18:]].sum(axis=1) / df["n_messages"].clip(lower=1)
    df["weekend_share"] = df["n_weekend"] / df["n_messages"].clip(lower=1)
    df["workhours_share"] = df["n_weekday_work"] / df["n_messages"].clip(lower=1)
    return df


def apply_user_filters(
    df: pd.DataFrame,
    *,
    min_messages: int,
    bot_filter: str,
    bot_min_messages: int,
    max_url_ratio: float,
    min_unique_ratio: float,
) -> pd.DataFrame:
    df = df.copy()
    df["is_low_activity"] = df["n_messages"] < min_messages

    heavy = df["n_messages"] >= bot_min_messages
    many_links = df["url_ratio"] >= max_url_ratio
    repetitive = (
        (df["n_text_messages"] >= bot_min_messages)
        & (df["unique_text_ratio"] <= min_unique_ratio)
    )
    df["is_bot_suspected"] = heavy & (many_links | repetitive)

    drop_bots = bot_filter == "drop"
    df["keep"] = ~df["is_low_activity"] & ~(drop_bots & df["is_bot_suspected"])

    first = [
        "user_id", "keep", "is_low_activity", "is_bot_suspected",
        "n_messages", "n_chats", "n_text_messages", "active_days",
        "first_ts", "last_ts", "avg_msgs_per_day", "active_day_ratio",
        "n_url", "url_ratio", "n_unique_texts_approx", "unique_text_ratio",
        "n_mention", "n_hashtag", "avg_chars", "avg_text_chars",
        "night_share", "evening_share", "weekend_share", "workhours_share",
    ]
    rest = [c for c in df.columns if c not in first]
    return df[first + rest]


def build_chat_stats(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT
            chat_id,
            COUNT(*) AS n_messages,
            COUNT(DISTINCT user_id) AS n_users,
            MIN(date_ts) AS first_ts,
            MAX(date_ts) AS last_ts,
            SUM(CASE WHEN text_clean <> '' THEN 1 ELSE 0 END) AS n_text_messages,
            AVG(text_chars) AS avg_chars,
            SUM(has_url) AS n_url
        FROM messages_clean
        GROUP BY chat_id
        ORDER BY n_messages DESC
        """,
        conn,
    )


def write_df(df: pd.DataFrame, path: Path, compression: str = "zstd") -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False, compression=compression)
    tmp.replace(path)
    return len(df)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-messages", type=int, default=5,
                        help="минимум сообщений для профиля пользователя (по умолчанию 5)")
    parser.add_argument("--min-chat-messages", type=int, default=10,
                        help="отбрасывать чаты с меньшим числом валидных сообщений (0 = не отбрасывать)")
    parser.add_argument("--min-date", default="2013-08-01",
                        help="нижняя граница дат, YYYY-MM-DD")
    parser.add_argument("--max-date", default=None,
                        help="верхняя граница дат, YYYY-MM-DD (по умолчанию завтра)")
    parser.add_argument("--keep-service", action="store_true",
                        help="не удалять служебные сообщения")
    parser.add_argument("--bot-filter", choices=("flag", "drop", "off"), default="drop",
                        help="flag=только пометить, drop=исключить (по умолчанию), off=не учитывать")
    parser.add_argument("--bot-min-messages", type=int, default=100,
                        help="с какого числа сообщений проверять на бота")
    parser.add_argument("--max-url-ratio", type=float, default=0.8,
                        help="доля сообщений со ссылками для подозрения на бота")
    parser.add_argument("--min-unique-ratio", type=float, default=0.02,
                        help="доля уникальных текстов для подозрения на бота")
    parser.add_argument("--ner-min-chars", type=int, default=3,
                        help="минимум символов в тексте для NER")
    parser.add_argument("--chunk-size", type=int, default=200_000)
    parser.add_argument("--compression", default="zstd",
                        choices=("zstd", "snappy", "gzip", "brotli"))
    args = parser.parse_args()

    if not args.db.exists():
        print(f"База не найдена: {args.db}\nСначала запустите parse_dataset.py", file=sys.stderr)
        return 1

    if args.max_date:
        max_ts = parse_date(args.max_date) + 86_400  # конец указанных суток
        max_date = args.max_date
    else:
        max_ts = int(datetime.now(timezone.utc).timestamp()) + 86_400
        max_date = datetime.fromtimestamp(max_ts, tz=timezone.utc).date().isoformat()
    min_ts = parse_date(args.min_date)
    started = datetime.now(timezone.utc)

    conn = sqlite3.connect(args.db)
    conn.create_function("regexp", 2, sqlite_regexp, deterministic=True)
    conn.execute("PRAGMA temp_store=FILE")

    try:
        counts = build_messages_clean(
            conn,
            min_ts=min_ts,
            max_ts=max_ts,
            keep_service=args.keep_service,
            min_chat_messages=args.min_chat_messages,
        )
        n_source = counts["source"]
        n_clean = counts["clean"]
        n_service = counts["service"]
        n_small_chats = counts["small_chats"]
        n_small_chat_groups = counts["small_chat_groups"]

        users = apply_user_filters(
            build_user_stats(conn),
            min_messages=args.min_messages,
            bot_filter=args.bot_filter,
            bot_min_messages=args.bot_min_messages,
            max_url_ratio=args.max_url_ratio,
            min_unique_ratio=args.min_unique_ratio,
        )
        chats = build_chat_stats(conn)

        out = args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        comp = args.compression

        n_chats = write_df(chats, out / "chats.parquet", comp)
        n_users = write_df(users, out / "users.parquet", comp)

        conn.execute("DROP TABLE IF EXISTS temp.kept_users")
        conn.execute("CREATE TEMP TABLE kept_users (user_id INTEGER PRIMARY KEY)")
        kept = users.loc[users["keep"], ["user_id"]]
        conn.executemany(
            "INSERT INTO kept_users(user_id) VALUES (?)",
            kept.itertuples(index=False, name=None),
        )
        conn.commit()

        n_messages_clean = export_query(
            conn,
            """
            SELECT chat_id, message_id, user_id, reply_message_id, date_ts,
                   datetime_utc, text_clean, text_chars, word_count,
                   has_url, has_mention, has_hashtag
            FROM messages_clean
            """,
            out / "messages_clean.parquet",
            chunk_size=args.chunk_size,
            compression=comp,
        )

        n_messages_kept = export_query(
            conn,
            """
            SELECT m.chat_id, m.message_id, m.user_id, m.reply_message_id,
                   m.date_ts, m.datetime_utc, m.text_clean, m.text_chars,
                   m.word_count, m.has_url, m.has_mention, m.has_hashtag
            FROM messages_clean m
            JOIN kept_users k ON k.user_id = m.user_id
            """,
            out / "messages_kept.parquet",
            chunk_size=args.chunk_size,
            compression=comp,
        )

        # Для NER: только непустые тексты, без точных повторов одного
        # пользователя в одном чате (экономит запросы к Nominatim).
        n_for_ner = export_query(
            conn,
            """
            SELECT chat_id, message_id, user_id, date_ts, datetime_utc,
                   text_clean, text_chars, word_count
            FROM (
                SELECT m.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY m.chat_id, m.user_id, m.text_clean
                           ORDER BY m.date_ts, m.message_id
                       ) AS rn
                FROM messages_clean m
                JOIN kept_users k ON k.user_id = m.user_id
                WHERE m.text_clean <> '' AND m.text_chars >= ?
            )
            WHERE rn = 1
            """,
            out / "messages_for_ner.parquet",
            params=(args.ner_min_chars,),
            chunk_size=args.chunk_size,
            compression=comp,
        )

        summary = {
            "generated_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_db": str(args.db),
            "output_dir": str(out),
            "params": {
                "min_messages": args.min_messages,
                "min_chat_messages": args.min_chat_messages,
                "min_date": args.min_date,
                "max_date": max_date,
                "keep_service": args.keep_service,
                "bot_filter": args.bot_filter,
                "bot_min_messages": args.bot_min_messages,
                "max_url_ratio": args.max_url_ratio,
                "min_unique_ratio": args.min_unique_ratio,
                "ner_min_chars": args.ner_min_chars,
            },
            "counts": {
                "source_messages": n_source,
                "clean_messages": n_clean,
                "removed_messages": n_source - n_clean,
                "service_messages": n_service,
                "messages_from_small_chats": n_small_chats,
                "invalid_or_out_of_range": n_source - n_clean - n_service - n_small_chats,
                "chats": n_chats,
                "chats_dropped_as_small": n_small_chat_groups,
                "users_total": n_users,
                "users_kept": int(users["keep"].sum()),
                "users_low_activity": int(users["is_low_activity"].sum()),
                "users_bot_suspected": int(users["is_bot_suspected"].sum()),
                "messages_clean": n_messages_clean,
                "messages_kept": n_messages_kept,
                "messages_for_ner": n_for_ner,
            },
        }
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        c = summary["counts"]
        print(
            "Очистка завершена:\n"
            f"  сообщений: {c['source_messages']} -> {c['clean_messages']} "
            f"(удалено {c['removed_messages']}: сервисных {c['service_messages']}, "
            f"из малых чатов {c['messages_from_small_chats']})\n"
            f"  чатов: {c['chats']}; пользователей: {c['users_total']} -> "
            f"{c['users_kept']} (низкая активность: {c['users_low_activity']}, "
            f"боты: {c['users_bot_suspected']})\n"
            f"  для NER: {c['messages_for_ner']} текстов\n"
            f"  результат: {out}"
        )
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
