"""Контракты данных для этапов пайплайна.

Каждый контракт описывает обязательные колонки, типы, допустимые значения,
уникальность и простые бизнес-правила. Валидатор запускается перед этапом
и не даёт молча прогнать скрипт на несовместимом Parquet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

HOUR_COLS = tuple(f"h{h:02d}" for h in range(24))

MODEL_NUMERIC_FEATURES = (
    "log_n_messages",
    "local_evening_share",
    "local_night_share",
    "weekend_share",
    "hour_entropy",
    "tz_offset",
    "geo_lat",
    "geo_lon",
)

MODEL_FLAGS = ("has_geo", "geo_is_personal", "tz_reliable")
MODEL_CATEGORICAL = ("dominant_city", "geo_precision", "tz_source", "tz_name")
MODEL_COLUMNS = ("user_id", *MODEL_NUMERIC_FEATURES, *MODEL_FLAGS, *MODEL_CATEGORICAL)


@dataclass(frozen=True)
class Contract:
    name: str
    required: tuple[str, ...]
    dtypes: dict[str, str] = field(default_factory=dict)
    non_null: tuple[str, ...] = ()
    unique: tuple[str, ...] = ()
    allowed: dict[str, set] = field(default_factory=dict)
    ranges: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    exact: tuple[str, ...] | None = None
    custom: tuple[tuple[str, Callable[[pd.DataFrame], list[str]]], ...] = ()


def _dtype_ok(series: pd.Series, kind: str) -> bool:
    if kind == "int":
        return pd.api.types.is_integer_dtype(series)
    if kind == "float":
        return pd.api.types.is_float_dtype(series) or pd.api.types.is_integer_dtype(series)
    if kind == "str":
        return pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)
    if kind == "bool":
        return pd.api.types.is_bool_dtype(series)
    raise ValueError(f"Неизвестный тип контракта: {kind}")


def _both_or_none(left: str, right: str):
    def check(df: pd.DataFrame) -> list[str]:
        mismatch = (df[left].notna() != df[right].notna()).sum()
        return [] if mismatch == 0 else [
            f"{left} и {right}: {int(mismatch)} строк, где заполнено только одно поле"
        ]
    return check


def _status_ok_has_coords(df: pd.DataFrame) -> list[str]:
    part = df[df["status"] == "ok"] if "status" in df else df.iloc[0:0]
    bad = part["lat"].isna() | part["lon"].isna()
    return [] if not bad.any() else [
        f"status=ok без координат: {int(bad.sum())}"
    ]


def _task_status_consistent(df: pd.DataFrame) -> list[str]:
    bad = df["task_key"].notna() & df["status"].isna()
    return [] if not bad.any() else [
        f"task_key заполнен, а status пустой: {int(bad.sum())}"
    ]


def _user_geo_consistency(df: pd.DataFrame) -> list[str]:
    errors = []
    both = df["lat"].notna() & df["lon"].notna()
    either = df["lat"].notna() | df["lon"].notna()
    if (both != either).any():
        errors.append("lat/lon: заполнена только одна координата")
    mismatch = df["has_geo"] != both
    if mismatch.any():
        errors.append(f"has_geo не совпадает с наличием lat/lon: {int(mismatch.sum())}")
    return errors


def _model_geo_consistency(df: pd.DataFrame) -> list[str]:
    both = df["geo_lat"].notna() & df["geo_lon"].notna()
    mismatch = df["has_geo"] != both
    errors = []
    if mismatch.any():
        errors.append(f"has_geo не совпадает с geo_lat/geo_lon: {int(mismatch.sum())}")
    return errors


def _users_hours_sum(df: pd.DataFrame) -> list[str]:
    total = df[list(HOUR_COLS)].sum(axis=1)
    bad = total != df["n_messages"]
    return [] if not bad.any() else [
        f"сумма h00..h23 не равна n_messages: {int(bad.sum())} строк"
    ]


def _entities_counts(df: pd.DataFrame) -> list[str]:
    errors = []
    if (df["n_messages"] > df["n_mentions"]).any():
        errors.append("n_messages > n_mentions")
    if (df["n_users"] > df["n_messages"]).any():
        errors.append("n_users > n_messages")
    if (df["n_chats"] > df["n_messages"]).any():
        errors.append("n_chats > n_messages")
    return errors


def _clusters_sizes(df: pd.DataFrame) -> list[str]:
    errors = []
    for col, size_col in [
        ("geo_cluster", "geo_cluster_size"),
        ("behavior_cluster", "behavior_cluster_size"),
    ]:
        real = df.groupby(col)["user_id"].transform("size")
        if (real != df[size_col]).any():
            errors.append(f"{size_col} не совпадает с размером группы {col}")
    return errors


MESSAGES_BASE = (
    "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
    "text_clean", "text_chars", "word_count",
    "has_url", "has_mention", "has_hashtag",
)

CONTRACTS: dict[str, Contract] = {
    "messages_clean": Contract(
        name="messages_clean",
        required=MESSAGES_BASE + ("reply_message_id",),
        dtypes={
            "chat_id": "str", "message_id": "int", "user_id": "int",
            "date_ts": "int", "datetime_utc": "str", "text_clean": "str",
            "text_chars": "int", "word_count": "int",
            "has_url": "int", "has_mention": "int", "has_hashtag": "int",
        },
        non_null=MESSAGES_BASE,
        unique=("chat_id", "message_id"),
        ranges={
            "date_ts": (1, None), "text_chars": (0, None),
            "word_count": (0, None), "has_url": (0, 1),
            "has_mention": (0, 1), "has_hashtag": (0, 1),
        },
    ),
    "messages_kept": Contract(
        name="messages_kept",
        required=MESSAGES_BASE + ("reply_message_id",),
        dtypes={
            "chat_id": "str", "message_id": "int", "user_id": "int",
            "date_ts": "int", "datetime_utc": "str", "text_clean": "str",
            "text_chars": "int", "word_count": "int",
            "has_url": "int", "has_mention": "int", "has_hashtag": "int",
        },
        non_null=MESSAGES_BASE,
        unique=("chat_id", "message_id"),
        ranges={
            "date_ts": (1, None), "text_chars": (0, None),
            "word_count": (0, None), "has_url": (0, 1),
            "has_mention": (0, 1), "has_hashtag": (0, 1),
        },
    ),
    "messages_for_ner": Contract(
        name="messages_for_ner",
        required=(
            "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
            "text_clean", "text_chars", "word_count",
        ),
        dtypes={
            "chat_id": "str", "message_id": "int", "user_id": "int",
            "date_ts": "int", "datetime_utc": "str", "text_clean": "str",
            "text_chars": "int", "word_count": "int",
        },
        non_null=(
            "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
            "text_clean", "text_chars", "word_count",
        ),
        unique=("chat_id", "message_id"),
        ranges={"date_ts": (1, None), "text_chars": (3, None), "word_count": (0, None)},
    ),
    "users": Contract(
        name="users",
        required=(
            "user_id", "keep", "is_low_activity", "is_bot_suspected",
            "n_messages", "n_chats", "n_text_messages", "active_days",
            "first_ts", "last_ts", "avg_msgs_per_day", "active_day_ratio",
            "n_url", "url_ratio", "n_unique_texts_approx", "unique_text_ratio",
            "n_mention", "n_hashtag", "avg_chars", "avg_text_chars",
            "night_share", "evening_share", "weekend_share", "workhours_share",
            "n_weekend", "n_weekday_work", *HOUR_COLS,
        ),
        dtypes={
            "user_id": "int", "keep": "bool", "is_low_activity": "bool",
            "is_bot_suspected": "bool", "n_messages": "int", "n_chats": "int",
        },
        non_null=(
            "user_id", "keep", "n_messages", "n_chats", "active_days",
            "first_ts", "last_ts", *HOUR_COLS,
        ),
        unique=("user_id",),
        ranges={
            "n_messages": (1, None), "n_chats": (1, None),
            "active_days": (0, None), "active_day_ratio": (0, 1),
            "url_ratio": (0, 1), "unique_text_ratio": (0, 1),
            "night_share": (0, 1), "evening_share": (0, 1),
            "weekend_share": (0, 1), "workhours_share": (0, 1),
        },
        custom=(("сумма часов = n_messages", _users_hours_sum),),
    ),
    "chats": Contract(
        name="chats",
        required=(
            "chat_id", "n_messages", "n_users", "first_ts", "last_ts",
            "n_text_messages", "avg_chars", "n_url",
        ),
        dtypes={
            "chat_id": "str", "n_messages": "int", "n_users": "int",
            "first_ts": "int", "last_ts": "int",
            "n_text_messages": "int", "n_url": "int",
        },
        non_null=(
            "chat_id", "n_messages", "n_users", "first_ts", "last_ts",
            "n_text_messages", "avg_chars", "n_url",
        ),
        unique=("chat_id",),
        ranges={
            "n_messages": (1, None), "n_users": (1, None),
            "n_text_messages": (0, None), "n_url": (0, None),
        },
    ),
    "mentions": Contract(
        name="mentions",
        required=(
            "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
            "text_hash", "entity_text", "entity_normal", "entity_type",
            "start", "end", "is_geo_candidate", "context",
        ),
        dtypes={
            "chat_id": "str", "message_id": "int", "user_id": "int",
            "date_ts": "int", "datetime_utc": "str", "text_hash": "str",
            "entity_text": "str", "entity_normal": "str", "entity_type": "str",
            "start": "int", "end": "int", "is_geo_candidate": "bool",
            "context": "str",
        },
        non_null=(
            "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
            "text_hash", "entity_text", "entity_normal", "entity_type",
            "start", "end", "is_geo_candidate", "context",
        ),
        allowed={"entity_type": {"LOC", "ORG"}},
        ranges={"date_ts": (1, None), "start": (0, None), "end": (0, None)},
        custom=(
            ("end > start", lambda df: [] if (df["end"] > df["start"]).all() else ["есть спаны с end <= start"]),
        ),
    ),
    "entities": Contract(
        name="entities",
        required=(
            "entity_normal", "entity_type", "n_mentions", "n_messages",
            "n_users", "n_chats", "first_ts", "last_ts", "example_text",
            "is_geo_candidate", "needs_geocoding",
        ),
        dtypes={
            "entity_normal": "str", "entity_type": "str",
            "n_mentions": "int", "n_messages": "int", "n_users": "int",
            "n_chats": "int", "first_ts": "int", "last_ts": "int",
            "is_geo_candidate": "bool", "needs_geocoding": "bool",
        },
        non_null=(
            "entity_normal", "entity_type", "n_mentions", "n_messages",
            "n_users", "n_chats", "first_ts", "last_ts", "is_geo_candidate",
            "needs_geocoding",
        ),
        unique=("entity_normal", "entity_type"),
        allowed={"entity_type": {"LOC", "ORG"}},
        ranges={
            "n_mentions": (1, None), "n_messages": (1, None),
            "n_users": (1, None), "n_chats": (1, None),
        },
        custom=(("счётчики сущностей", _entities_counts),),
    ),
    "geocodes": Contract(
        name="geocodes",
        required=(
            "task_key", "query", "entity_normal", "entity_type", "scope",
            "anchor", "n_mentions", "n_users", "n_chats", "status",
            "lat", "lon", "display_name", "importance", "country_code",
        ),
        dtypes={
            "task_key": "str", "query": "str", "entity_normal": "str",
            "entity_type": "str", "scope": "str", "anchor": "str",
            "n_mentions": "int", "n_users": "int", "n_chats": "int",
            "status": "str", "lat": "float", "lon": "float",
            "display_name": "str", "importance": "float",
            "country_code": "str",
        },
        non_null=(
            "task_key", "query", "entity_normal", "entity_type", "scope",
            "anchor", "n_mentions", "n_users", "n_chats", "status",
        ),
        unique=("task_key",),
        allowed={
            "entity_type": {"LOC", "ORG"},
            "scope": {"city", "region", "local"},
            "status": {"ok", "not_found", "low_confidence", "wrong_region",
                       "wrong_type", "too_broad", "error"},
        },
        ranges={
            "n_mentions": (1, None), "n_users": (1, None), "n_chats": (1, None),
            "lat": (-90, 90), "lon": (-180, 180), "importance": (0, 1),
        },
        custom=(("status=ok имеет координаты", _status_ok_has_coords),),
    ),
    "mentions_geo": Contract(
        name="mentions_geo",
        required=(
            "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
            "text_hash", "entity_text", "entity_normal", "entity_type",
            "start", "end", "is_geo_candidate", "context", "task_key",
            "lat", "lon", "status", "display_name", "country_code", "importance",
        ),
        dtypes={
            "chat_id": "str", "message_id": "int", "user_id": "int",
            "date_ts": "int", "datetime_utc": "str", "text_hash": "str",
            "entity_normal": "str", "entity_type": "str",
            "start": "int", "end": "int", "is_geo_candidate": "bool",
            "task_key": "str", "lat": "float", "lon": "float",
            "status": "str", "country_code": "str", "importance": "float",
        },
        non_null=(
            "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
            "text_hash", "entity_text", "entity_normal", "entity_type",
            "start", "end", "is_geo_candidate", "context",
        ),
        allowed={"entity_type": {"LOC", "ORG"}},
        ranges={"date_ts": (1, None), "start": (0, None), "end": (0, None)},
        custom=(
            ("task_key/status", _task_status_consistent),
            ("status=ok имеет координаты", _status_ok_has_coords),
        ),
    ),
    "anchors": Contract(
        name="anchors",
        required=("level", "id", "anchor", "n_mentions", "share"),
        dtypes={
            "level": "str", "id": "str", "anchor": "str",
            "n_mentions": "int", "share": "float",
        },
        non_null=("level", "id", "anchor", "n_mentions", "share"),
        unique=("level", "id"),
        allowed={"level": {"chat", "user"}},
        ranges={"n_mentions": (1, None), "share": (0, 1)},
    ),
    "user_geo": Contract(
        name="user_geo",
        required=(
            "user_id", "n_messages", "n_chats", "chat_anchor",
            "chat_anchor_share", "n_geo_mentions", "n_geo_messages",
            "n_geo_chats", "n_cities", "dominant_city", "dominant_share",
            "dominant_source", "lat", "lon", "median_lat", "median_lon",
            "radius_km", "country_code", "geo_precision", "geo_source",
            "geo_confidence", "has_geo", "top_cities_json",
        ),
        dtypes={
            "user_id": "int", "n_messages": "int", "n_chats": "int",
            "chat_anchor_share": "float", "n_geo_mentions": "int",
            "n_geo_messages": "int", "n_geo_chats": "int", "n_cities": "int",
            "dominant_share": "float", "lat": "float", "lon": "float",
            "median_lat": "float", "median_lon": "float",
            "radius_km": "float", "geo_confidence": "float", "has_geo": "bool",
        },
        non_null=("user_id", "n_messages", "n_chats", "has_geo"),
        unique=("user_id",),
        allowed={
            "geo_precision": {"city", "local_anchor", "region", "chat_anchor", "none"},
            "geo_source": {"mentions", "chat_anchor", "none"},
        },
        ranges={
            "n_messages": (1, None), "n_chats": (1, None),
            "chat_anchor_share": (0, 1), "n_geo_mentions": (0, None),
            "n_geo_messages": (0, None), "n_geo_chats": (0, None),
            "n_cities": (0, None), "dominant_share": (0, 1),
            "lat": (-90, 90), "lon": (-180, 180),
            "radius_km": (0, None), "geo_confidence": (0, 1),
        },
        custom=(("lat/lon/has_geo", _user_geo_consistency),),
    ),
    "user_time": Contract(
        name="user_time",
        required=(
            "user_id", "tz_offset", "tz_name", "tz_source", "tz_confidence",
            "tz_reliable", "sleep_start_local", "sleep_end_local",
            "sleep_mid_local", "sleep_share", "local_peak_hour",
            "local_night_share", "local_morning_share", "local_day_share",
            "local_evening_share", "n_active_hours", "hour_entropy",
        ),
        dtypes={
            "user_id": "int", "tz_offset": "int", "tz_confidence": "float",
            "tz_reliable": "bool", "sleep_start_local": "int",
            "sleep_end_local": "int", "sleep_mid_local": "float",
            "sleep_share": "float", "local_peak_hour": "int",
            "local_night_share": "float", "local_morning_share": "float",
            "local_day_share": "float", "local_evening_share": "float",
            "n_active_hours": "int", "hour_entropy": "float",
        },
        non_null=(
            "user_id", "tz_offset", "tz_confidence", "tz_reliable",
            "sleep_start_local", "sleep_end_local", "sleep_mid_local",
            "sleep_share", "local_peak_hour", "local_night_share",
            "local_morning_share", "local_day_share", "local_evening_share",
            "n_active_hours", "hour_entropy",
        ),
        unique=("user_id",),
        allowed={
            "tz_source": {"geo_city", "chat_anchor", "geo_longitude", "activity"},
            "tz_geo_status": {"match", "near", "conflict", "no_geo", "no_data"},
        },
        ranges={
            "tz_offset": (-12, 14), "tz_confidence": (0, 1),
            "sleep_start_local": (0, 23), "sleep_end_local": (0, 23),
            "sleep_mid_local": (0, 24), "sleep_share": (0, 1),
            "local_peak_hour": (0, 23), "local_night_share": (0, 1),
            "local_morning_share": (0, 1), "local_day_share": (0, 1),
            "local_evening_share": (0, 1), "n_active_hours": (0, 24),
            "hour_entropy": (0, 1),
        },
    ),
    "user_features": Contract(
        name="user_features",
        required=(
            "user_id", "keep", "n_messages", "n_chats", "active_days",
            *HOUR_COLS, "dominant_city", "lat", "lon", "has_geo",
            "tz_offset", "tz_name", "tz_source", "tz_confidence",
            "tz_reliable", "local_night_share", "local_evening_share",
            "hour_entropy",
        ),
        dtypes={"user_id": "int", "keep": "bool", "has_geo": "bool",
                "tz_reliable": "bool", "tz_offset": "int"},
        non_null=("user_id", "keep", "n_messages", "n_chats", "has_geo",
                  "tz_offset", "tz_confidence", "tz_reliable"),
        unique=("user_id",),
        custom=(("сумма часов = n_messages", _users_hours_sum),),
    ),
    "user_features_model": Contract(
        name="user_features_model",
        required=MODEL_COLUMNS,
        dtypes={
            "user_id": "int",
            **{c: "float" for c in MODEL_NUMERIC_FEATURES},
            **{c: "bool" for c in MODEL_FLAGS},
        },
        non_null=(
            "user_id", "log_n_messages", "local_evening_share",
            "local_night_share", "weekend_share", "hour_entropy",
            "tz_offset", "has_geo", "geo_is_personal", "tz_reliable",
        ),
        unique=("user_id",),
        exact=MODEL_COLUMNS,
        ranges={
            "log_n_messages": (0, None), "local_evening_share": (0, 1),
            "local_night_share": (0, 1), "weekend_share": (0, 1),
            "hour_entropy": (0, 1), "tz_offset": (-12, 14),
            "geo_lat": (-90, 90), "geo_lon": (-180, 180),
        },
        custom=(("has_geo и geo_lat/geo_lon", _model_geo_consistency),),
    ),
    "user_clusters": Contract(
        name="user_clusters",
        required=(
            "user_id", "geo_cluster", "geo_cluster_name", "behavior_cluster",
            "behavior_cluster_name", "combined_segment", "pca_x", "pca_y",
            "dominant_city", "tz_offset", "tz_name", "n_messages", "has_geo",
            "geo_is_personal", "tz_reliable", "geo_cluster_size",
            "behavior_cluster_size", "clustering_space",
        ),
        dtypes={
            "user_id": "int", "geo_cluster": "int", "behavior_cluster": "int",
            "pca_x": "float", "pca_y": "float", "n_messages": "int",
            "has_geo": "bool", "geo_is_personal": "bool", "tz_reliable": "bool",
            "geo_cluster_size": "int", "behavior_cluster_size": "int",
            "clustering_space": "str",
        },
        non_null=(
            "user_id", "geo_cluster", "geo_cluster_name", "behavior_cluster",
            "behavior_cluster_name", "combined_segment", "pca_x", "pca_y",
            "n_messages", "has_geo", "geo_is_personal", "tz_reliable",
            "geo_cluster_size", "behavior_cluster_size", "clustering_space",
        ),
        unique=("user_id",),
        allowed={
            "clustering_space": {"place_time", "time_only"},
        },
        ranges={"n_messages": (1, None), "geo_cluster_size": (1, None),
                "behavior_cluster_size": (1, None)},
        custom=(("размеры кластеров", _clusters_sizes),),
    ),
    "behavior_profiles": Contract(
        name="behavior_profiles",
        required=(
            "behavior_cluster", "n_users", "mean_log_n_messages",
            "mean_local_evening_share", "mean_local_night_share",
            "mean_weekend_share", "mean_hour_entropy",
            "z_log_n_messages", "z_local_evening_share",
            "z_local_night_share", "z_weekend_share", "z_hour_entropy",
            "profile",
        ),
        dtypes={
            "behavior_cluster": "int", "n_users": "int",
            **{c: "float" for c in (
                "mean_log_n_messages", "mean_local_evening_share",
                "mean_local_night_share", "mean_weekend_share",
                "mean_hour_entropy", "z_log_n_messages",
                "z_local_evening_share", "z_local_night_share",
                "z_weekend_share", "z_hour_entropy",
            )},
        },
        non_null=(
            "behavior_cluster", "n_users", "mean_log_n_messages",
            "mean_local_evening_share", "mean_local_night_share",
            "mean_weekend_share", "mean_hour_entropy", "profile",
        ),
        unique=("behavior_cluster",),
        ranges={"n_users": (1, None)},
    ),
}


def validate_contract(df: pd.DataFrame, contract: Contract) -> list[str]:
    errors: list[str] = []
    cols = set(df.columns)

    if contract.exact is not None:
        expected = set(contract.exact)
        missing = expected - cols
        extra = cols - expected
        if missing:
            errors.append(f"нет колонок: {', '.join(sorted(missing))}")
        if extra:
            errors.append(f"лишние колонки: {', '.join(sorted(extra))}")
    else:
        missing = set(contract.required) - cols
        if missing:
            errors.append(f"нет колонок: {', '.join(sorted(missing))}")

    for col, kind in contract.dtypes.items():
        if col in df.columns and not _dtype_ok(df[col], kind):
            errors.append(f"{col}: ожидался {kind}, фактически {df[col].dtype}")

    for col in contract.non_null:
        if col in df.columns:
            n = int(df[col].isna().sum())
            if n:
                errors.append(f"{col}: {n} пустых значений")

    if contract.unique and all(c in df.columns for c in contract.unique):
        n = int(df.duplicated(list(contract.unique)).sum())
        if n:
            errors.append(f"дубликаты по {contract.unique}: {n}")

    for col, allowed in contract.allowed.items():
        if col in df.columns:
            bad = df[col].notna() & ~df[col].isin(allowed)
            if bad.any():
                values = sorted(set(df.loc[bad, col].astype(str).head(5)))
                errors.append(f"{col}: недопустимые значения {values}")

    for col, (lo, hi) in contract.ranges.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        bad = series.notna()
        if lo is not None:
            bad &= series < lo
        if hi is not None:
            bad &= series > hi
        if bad.any():
            errors.append(f"{col}: значения вне диапазона [{lo}, {hi}] ({int(bad.sum())})")

    for description, check in contract.custom:
        try:
            for message in check(df):
                errors.append(f"{description}: {message}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{description}: ошибка проверки {type(exc).__name__}: {exc}")

    return errors
