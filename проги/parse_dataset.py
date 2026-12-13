"""ETL: загрузка сырых JSON-дампов Telegram в нормализованную SQLite-базу.

Формат исходника (проверен на датасете): JSON-массив объектов вида
    {"message_id": int, "date": int (unix UTC), "reply_message_id": int|null,
     "user_id": int, "text": str}

Использование:
    python parse_dataset.py                      # один файл по умолчанию
    python parse_dataset.py --input path.json
    python parse_dataset.py --all                # вся папка датасета
    python parse_dataset.py --all --replace      # перезалить всё
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import ijson

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "Датасет" / "telegram"
DEFAULT_DB = PROJECT_ROOT / "data" / "telegram.db"

INSERT_BATCH = 50_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    chat_id         TEXT    NOT NULL,
    message_id      INTEGER NOT NULL,
    user_id         INTEGER NOT NULL,
    reply_message_id INTEGER,
    date_ts         INTEGER NOT NULL,
    datetime_utc    TEXT    NOT NULL,
    text_raw        TEXT    NOT NULL,
    text_clean      TEXT    NOT NULL,
    text_chars      INTEGER NOT NULL,
    word_count      INTEGER NOT NULL,
    has_url         INTEGER NOT NULL,
    has_mention     INTEGER NOT NULL,
    has_hashtag     INTEGER NOT NULL,
    PRIMARY KEY (chat_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_messages_user ON messages(user_id);
CREATE INDEX IF NOT EXISTS idx_messages_date ON messages(date_ts);

CREATE TABLE IF NOT EXISTS ingest_log (
    chat_id      TEXT PRIMARY KEY,
    source_file  TEXT NOT NULL,
    imported_at  TEXT NOT NULL,
    n_messages   INTEGER NOT NULL,
    n_users      INTEGER NOT NULL,
    first_ts     INTEGER NOT NULL,
    last_ts      INTEGER NOT NULL
);
"""

_WS_RE = re.compile(r"[\s\u200b\u200c\u200d\ufeff]+")
_URL_RE = re.compile(r"https?://|www\.|t\.me/", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{3,}")
_HASHTAG_RE = re.compile(r"(?<!\w)#\w+")


def clean_text(text: str) -> str:
    """Убирает невидимые символы и схлопывает пробелы, сохраняя регистр."""
    return _WS_RE.sub(" ", text).strip()


def iter_messages(path: Path):
    """Потоково читает JSON-массив, не загружая файл целиком в память."""
    with path.open("r", encoding="utf-8") as f:
        yield from ijson.items(f, "item")


def row_from_message(chat_id: str, m: dict) -> tuple | None:
    user_id = m.get("user_id")
    date_ts = m.get("date")
    message_id = m.get("message_id")
    if not isinstance(user_id, int) or not isinstance(date_ts, int):
        return None
    if not isinstance(message_id, int):
        return None

    text = m.get("text") or ""
    if not isinstance(text, str):
        text = str(text)
    text_clean = clean_text(text)
    dt = datetime.fromtimestamp(date_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    reply = m.get("reply_message_id")
    if not isinstance(reply, int):
        reply = None

    return (
        chat_id,
        message_id,
        user_id,
        reply,
        date_ts,
        dt,
        text,
        text_clean,
        len(text_clean),
        len(text_clean.split()),
        int(bool(_URL_RE.search(text_clean))),
        int(bool(_MENTION_RE.search(text_clean))),
        int(bool(_HASHTAG_RE.search(text_clean))),
    )


def ingest_file(
    conn: sqlite3.Connection,
    path: Path,
    *,
    limit: int | None = None,
    replace: bool = False,
) -> dict:
    chat_id = path.stem
    started = time.perf_counter()

    if replace:
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM ingest_log WHERE chat_id = ?", (chat_id,))

    sql = """
        INSERT OR REPLACE INTO messages (
            chat_id, message_id, user_id, reply_message_id, date_ts, datetime_utc,
            text_raw, text_clean, text_chars, word_count,
            has_url, has_mention, has_hashtag
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    batch: list[tuple] = []
    n_read = n_skipped = 0

    for msg in iter_messages(path):
        if limit is not None and n_read >= limit:
            break
        n_read += 1
        row = row_from_message(chat_id, msg)
        if row is None:
            n_skipped += 1
            continue
        batch.append(row)

        if len(batch) >= INSERT_BATCH:
            conn.executemany(sql, batch)
            batch.clear()

    if batch:
        conn.executemany(sql, batch)
        batch.clear()

    # Считаем фактическое состояние в БД: так корректно учитываются точные
    # дубликаты message_id внутри файла и повторные запуски.
    n_stored, n_users, first_ts, last_ts = conn.execute(
        """
        SELECT COUNT(*), COUNT(DISTINCT user_id), MIN(date_ts), MAX(date_ts)
        FROM messages WHERE chat_id = ?
        """,
        (chat_id,),
    ).fetchone()
    n_dupes = max(0, n_read - n_skipped - n_stored)

    if n_stored:
        conn.execute(
            """
            INSERT OR REPLACE INTO ingest_log
                (chat_id, source_file, imported_at, n_messages, n_users, first_ts, last_ts)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chat_id,
                path.name,
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                n_stored,
                n_users,
                first_ts,
                last_ts,
            ),
        )
    conn.commit()

    return {
        "chat_id": chat_id,
        "read": n_read,
        "saved": n_stored,
        "skipped": n_skipped,
        "duplicates": n_dupes,
        "users": n_users,
        "first": first_ts,
        "last": last_ts,
        "seconds": time.perf_counter() - started,
    }


def fmt_ts(ts: int | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def print_report(res: dict) -> None:
    print(
        f"[{res['chat_id']}] прочитано={res['read']} в БД={res['saved']} "
        f"пропущено={res['skipped']} дубликатов={res['duplicates']} "
        f"пользователей={res['users']}"
    )
    print(
        f"  период UTC: {fmt_ts(res['first'])} -> {fmt_ts(res['last'])}; "
        f"время: {res['seconds']:.2f} c"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="один JSON-файл чата")
    parser.add_argument("--inputs", nargs="+", type=Path,
                        help="несколько JSON-файлов чатов")
    parser.add_argument("--all", action="store_true", help="обработать всю папку")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help=f"папка с JSON (по умолчанию: {DEFAULT_DATASET})")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                        help=f"путь к SQLite (по умолчанию: {DEFAULT_DB})")
    parser.add_argument("--limit", type=int, help="максимум сообщений на файл")
    parser.add_argument("--replace", action="store_true", help="удалить старые записи чата")
    args = parser.parse_args()

    if args.inputs:
        files = [
            p if p.is_absolute() or p.exists() else args.dataset / p
            for p in args.inputs
        ]
    elif args.all:
        files = sorted(args.dataset.glob("*.json"))
    elif args.input:
        files = [args.input]
    else:
        files = [DEFAULT_DATASET / "vlg2ch.json"]
    if not files or not all(f.exists() for f in files):
        print(f"Файлы не найдены: {files}", file=sys.stderr)
        return 1

    args.db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)

    ok = failed = 0
    for path in files:
        try:
            print_report(ingest_file(conn, path, limit=args.limit, replace=args.replace))
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[{path.name}] ОШИБКА: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed += 1

    total_msgs, total_users = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT user_id) FROM messages"
    ).fetchone()
    print(f"\nИтого в БД: чатов={ok} сообщений={total_msgs} уникальных пользователей={total_users}")
    if failed:
        print(f"Файлов с ошибками: {failed}", file=sys.stderr)
    print(f"БД: {args.db}")
    conn.close()
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
