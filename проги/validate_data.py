"""Проверка всех артефактов пайплайна по контрактам.

Запуск:
    python validate_data.py
    python validate_data.py --json-out data/validation_report.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from contracts import CONTRACTS, validate_contract

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "data"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "validation_report.json"

FILES = {
    "messages_clean": "filtered/messages_clean.parquet",
    "messages_kept": "filtered/messages_kept.parquet",
    "messages_for_ner": "filtered/messages_for_ner.parquet",
    "users": "filtered/users.parquet",
    "chats": "filtered/chats.parquet",
    "mentions": "ner/mentions.parquet",
    "entities": "ner/entities.parquet",
    "geocodes": "geo/geocodes.parquet",
    "mentions_geo": "geo/mentions_geo.parquet",
    "anchors": "geo/anchors.parquet",
    "user_geo": "features/user_geo.parquet",
    "user_time": "features/user_time.parquet",
    "user_features": "features/user_features.parquet",
    "user_features_model": "features/user_features_model.parquet",
    "user_clusters": "clusters/user_clusters.parquet",
    "behavior_profiles": "clusters/behavior_profiles.parquet",
}


def check_files(data_dir: Path) -> list[dict]:
    results = []
    for name, rel in FILES.items():
        path = data_dir / rel
        item = {"name": name, "path": str(path), "rows": 0, "ok": False, "errors": []}
        if not path.exists():
            item["errors"].append("файл не найден")
            results.append(item)
            continue
        try:
            df = pd.read_parquet(path)
            item["rows"] = int(len(df))
            item["errors"] = validate_contract(df, CONTRACTS[name])
            item["ok"] = not item["errors"]
        except Exception as exc:  # noqa: BLE001
            item["errors"].append(f"{type(exc).__name__}: {exc}")
        results.append(item)
    return results


def check_sqlite(data_dir: Path) -> dict:
    path = data_dir / "telegram.db"
    result = {"path": str(path), "ok": False, "errors": [], "counts": {}}
    if not path.exists():
        result["errors"].append("файл не найден")
        return result

    try:
        conn = sqlite3.connect(path)
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        needed = {"messages", "ingest_log"}
        missing = needed - tables
        if missing:
            result["errors"].append(f"нет таблиц: {', '.join(sorted(missing))}")
            return result

        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(messages)")
        }
        required = {
            "chat_id", "message_id", "user_id", "reply_message_id", "date_ts",
            "datetime_utc", "text_raw", "text_clean", "text_chars",
            "word_count", "has_url", "has_mention", "has_hashtag",
        }
        missing_cols = required - columns
        if missing_cols:
            result["errors"].append(
                f"messages: нет колонок {', '.join(sorted(missing_cols))}"
            )

        n_messages = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        n_users = conn.execute("SELECT COUNT(DISTINCT user_id) FROM messages").fetchone()[0]
        n_chats = conn.execute("SELECT COUNT(DISTINCT chat_id) FROM messages").fetchone()[0]
        result["counts"] = {
            "messages": int(n_messages),
            "users": int(n_users),
            "chats": int(n_chats),
        }
        if n_messages <= 0 or n_chats <= 0:
            result["errors"].append("messages пустая")

        bad = conn.execute(
            """
            SELECT l.chat_id, l.n_messages, COUNT(m.message_id)
            FROM ingest_log l
            LEFT JOIN messages m ON m.chat_id = l.chat_id
            GROUP BY l.chat_id
            HAVING l.n_messages != COUNT(m.message_id)
            """
        ).fetchall()
        if bad:
            result["errors"].append(f"ingest_log не совпадает с messages: {bad[:5]}")

        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            result["errors"].append(f"PRAGMA integrity_check: {integrity}")
        conn.close()
        result["ok"] = not result["errors"]
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result


def check_cross_artifacts(data_dir: Path) -> list[str]:
    errors: list[str] = []
    try:
        users = pd.read_parquet(data_dir / "filtered" / "users.parquet")
        kept = set(int(x) for x in users.loc[users["keep"], "user_id"])
        if not kept:
            return ["users: нет оставленных пользователей"]

        for name, rel in [
            ("user_geo", "features/user_geo.parquet"),
            ("user_time", "features/user_time.parquet"),
            ("user_features", "features/user_features.parquet"),
            ("user_features_model", "features/user_features_model.parquet"),
            ("user_clusters", "clusters/user_clusters.parquet"),
        ]:
            df = pd.read_parquet(data_dir / rel)
            ids = set(int(x) for x in df["user_id"])
            missing = kept - ids
            extra = ids - kept
            if missing:
                errors.append(f"{name}: нет {len(missing)} оставленных пользователей")
            if extra:
                errors.append(f"{name}: {len(extra)} лишних пользователей")

        messages_kept = pd.read_parquet(data_dir / "filtered" / "messages_kept.parquet")
        bad_users = set(int(x) for x in messages_kept["user_id"]) - kept
        if bad_users:
            errors.append(f"messages_kept: пользователи вне keep: {len(bad_users)}")

        messages_clean = pd.read_parquet(data_dir / "filtered" / "messages_clean.parquet")
        if len(messages_kept) > len(messages_clean):
            errors.append("messages_kept больше messages_clean")

        messages_ner = pd.read_parquet(data_dir / "filtered" / "messages_for_ner.parquet")
        bad_users = set(int(x) for x in messages_ner["user_id"]) - kept
        if bad_users:
            errors.append(f"messages_for_ner: пользователи вне keep: {len(bad_users)}")

        mentions = pd.read_parquet(data_dir / "ner" / "mentions.parquet")
        mentions_geo = pd.read_parquet(data_dir / "geo" / "mentions_geo.parquet")
        if len(mentions) != len(mentions_geo):
            errors.append(
                f"mentions и mentions_geo разной длины: {len(mentions)} vs {len(mentions_geo)}"
            )
        bad_users = set(int(x) for x in mentions["user_id"]) - kept
        if bad_users:
            errors.append(f"mentions: пользователи вне keep: {len(bad_users)}")

        model = pd.read_parquet(data_dir / "features" / "user_features_model.parquet")
        if "has_geo" in model:
            geo_mismatch = (
                model["has_geo"] != (model["geo_lat"].notna() & model["geo_lon"].notna())
            ).sum()
            if geo_mismatch:
                errors.append(f"user_features_model: has_geo расходится с координатами: {int(geo_mismatch)}")

        clusters = pd.read_parquet(data_dir / "clusters" / "user_clusters.parquet")
        if len(clusters) != len(kept):
            errors.append(f"user_clusters: {len(clusters)} строк вместо {len(kept)}")

    except Exception as exc:  # noqa: BLE001
        errors.append(f"кросс-проверки: {type(exc).__name__}: {exc}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Нет папки: {args.data_dir}", file=sys.stderr)
        return 1

    file_results = check_files(args.data_dir)
    sqlite_result = check_sqlite(args.data_dir)
    cross_errors = check_cross_artifacts(args.data_dir)

    total_errors = sum(len(x["errors"]) for x in file_results)
    total_errors += len(sqlite_result["errors"]) + len(cross_errors)
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_dir": str(args.data_dir),
        "ok": total_errors == 0,
        "total_errors": total_errors,
        "files": file_results,
        "sqlite": sqlite_result,
        "cross": cross_errors,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for item in file_results:
        status = "OK" if item["ok"] else "ERROR"
        print(f"[{status:5}] {item['name']:20} rows={item['rows']}")
        for error in item["errors"]:
            print(f"        - {error}")
    print(f"[{'OK' if sqlite_result['ok'] else 'ERROR':5}] sqlite               {sqlite_result['counts']}")
    for error in sqlite_result["errors"]:
        print(f"        - {error}")
    if cross_errors:
        print("[ERROR] cross-artifact checks")
        for error in cross_errors:
            print(f"        - {error}")
    else:
        print("[OK   ] cross-artifact checks")
    print(f"\nВсего ошибок: {total_errors}")
    print(f"Отчёт: {args.json_out}")
    return 0 if total_errors == 0 else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
