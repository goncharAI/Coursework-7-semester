"""Этап 3: временной профиль и оценка часового пояса пользователя.

Логика:
  - если известен доминирующий город, берём его часовой пояс как основной
    (это точнее, чем угадывать по активности в разговорном чате);
  - для городов вне словаря используем долготу;
  - для пользователей без гео пояс оценивается по суточному профилю
    (минимум ночью, активность днём/вечером);
  - активность всегда считается отдельно и сверяется с гео-оценкой.

Результат:
    data/features/user_time.parquet
    data/features/user_features.parquet   users + geo + time
    data/features/user_time_summary.json

Пример:
    python build_user_time.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_USERS = PROJECT_ROOT / "data" / "filtered" / "users.parquet"
DEFAULT_GEO = PROJECT_ROOT / "data" / "features" / "user_geo.parquet"
DEFAULT_OUT = PROJECT_ROOT / "data" / "features" / "user_time.parquet"
DEFAULT_COMBINED = PROJECT_ROOT / "data" / "features" / "user_features.parquet"
DEFAULT_SUMMARY = PROJECT_ROOT / "data" / "features" / "user_time_summary.json"

HOUR_COLS = [f"h{h:02d}" for h in range(24)]

# Типичный суточный профиль для оценки по активности.
TEMPLATE = np.array([
    -1.0, -1.0, -1.0, -1.0, -1.0, -0.9,
    -0.5, 0.1, 0.5, 0.8, 1.0, 1.0,
    0.9, 0.9, 0.9, 0.9, 0.9, 0.8,
    0.7, 0.6, 0.4, 0.2, 0.0, -0.6,
])

TZ_NAMES = {
    -12: "UTC-12", -11: "UTC-11", -10: "UTC-10", -9: "UTC-9",
    -8: "UTC-8", -7: "UTC-7", -6: "UTC-6", -5: "UTC-5",
    -4: "UTC-4", -3: "UTC-3", -2: "UTC-2", -1: "UTC-1",
    0: "UTC+0", 1: "UTC+1", 2: "UTC+2 (Калининград)",
    3: "UTC+3 (Москва)", 4: "UTC+4 (Самара)",
    5: "UTC+5 (Екатеринбург)", 6: "UTC+6 (Омск)",
    7: "UTC+7 (Новосибирск)", 8: "UTC+8 (Иркутск)",
    9: "UTC+9 (Якутск)", 10: "UTC+10 (Владивосток)",
    11: "UTC+11 (Магадан)", 12: "UTC+12 (Камчатка)",
    13: "UTC+13", 14: "UTC+14",
}

# Часовые пояса ключевых городов датасета на 2016–2018 гг.
CITY_TZ_OFFSETS = {
    "волгоград": 3, "саратов": 4, "пенза": 3, "уфа": 5, "самара": 4,
    "москва": 3, "санкт-петербург": 3, "краснодар": 3, "энгельс": 4,
    "ташкент": 5, "баку": 4, "пермь": 5, "ухта": 3, "удмуртия": 4,
    "саранск": 3, "крым": 3, "кемерово": 7, "владивосток": 10,
    "грозный": 3, "новосибирск": 7, "екатеринбург": 5, "иркутск": 8,
    "астрахань": 4, "ростов": 3, "казань": 3, "сочи": 3,
    "волжский": 3, "севастополь": 3, "киев": 3, "одесса": 3,
    "минск": 3, "париж": 1, "лондон": 0, "нью-йорк": -5,
    "берлин": 1, "рим": 1, "амстердам": 1,
}

CITY_ALIASES = {
    "сталинград": "волгоград",
    "ленинград": "санкт-петербург",
    "петербург": "санкт-петербург",
    "питер": "санкт-петербург",
    "спб": "санкт-петербург",
    "мск": "москва",
    "самар": "самара",
}


def city_norm(value) -> str:
    text = str(value or "").lower().replace("ё", "е").strip()
    return CITY_ALIASES.get(text, text)


def circular_diff(a: float, b: float) -> float:
    return (a - b + 12) % 24 - 12


def shift_hist(hist: np.ndarray, offset: int) -> np.ndarray:
    """UTC-гистограмма -> локальная: UTC 0 при offset=+3 становится 3."""
    return np.roll(hist, offset)


def smooth_circular(hist: np.ndarray) -> np.ndarray:
    return (np.roll(hist, -1) + 2 * hist + np.roll(hist, 1)) / 4.0


def find_sleep_window(local_hist: np.ndarray, length: int = 7) -> tuple[int, float]:
    smooth = smooth_circular(local_hist)
    best_start, best_sum = 0, None
    for start in range(24):
        total = sum(smooth[(start + i) % 24] for i in range(length))
        if best_sum is None or total < best_sum:
            best_start, best_sum = start, total
    return best_start, float(best_sum or 0.0)


def lon_expected_offset(lon: float) -> int:
    return int(math.floor(lon / 15.0 + 0.5))


def estimate_activity_offset(
    hist: np.ndarray,
    *,
    lon: float | None,
    full_range: bool,
) -> tuple[int, float]:
    """Оценка по активности. Возвращает (offset, margin)."""
    if lon is not None and not full_range:
        expected = lon_expected_offset(lon)
        candidates = range(max(-12, expected - 4), min(14, expected + 4) + 1)
    else:
        candidates = range(-12, 15)

    scores = []
    for offset in candidates:
        local = shift_hist(hist, offset)
        scores.append((float(np.dot(local, TEMPLATE)), offset))
    scores.sort(reverse=True)
    best_score, best_offset = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else best_score
    total = float(hist.sum()) or 1.0
    return int(best_offset), (best_score - second_score) / total


def status_from_delta(delta: float | None) -> str:
    if delta is None:
        return "no_data"
    if abs(delta) <= 1:
        return "match"
    if abs(delta) == 2:
        return "near"
    return "conflict"


def build_time_profiles(
    users: pd.DataFrame,
    geo: pd.DataFrame,
    *,
    min_messages: int,
    min_active_days: int,
    full_range: bool,
) -> pd.DataFrame:
    geo_cols = geo[[
        "user_id", "lat", "lon", "dominant_city", "geo_source",
        "geo_precision", "geo_confidence", "chat_anchor_share",
    ]].copy()
    df = users[users["keep"]].merge(geo_cols, on="user_id", how="left")

    rows = []
    for row in df.itertuples():
        hist = np.array([float(getattr(row, c)) for c in HOUR_COLS], dtype=float)
        total = float(hist.sum())
        n_messages = int(total)
        n_active_hours = int((hist > 0).sum())
        active_days = int(getattr(row, "active_days", 0) or 0)
        lon = float(row.lon) if pd.notna(row.lon) else None
        city = city_norm(row.dominant_city)
        known_tz = CITY_TZ_OFFSETS.get(city)
        geo_source = str(row.geo_source) if pd.notna(row.geo_source) else "none"
        geo_conf = float(row.geo_confidence) if pd.notna(row.geo_confidence) else 0.0
        chat_share = float(row.chat_anchor_share) if pd.notna(row.chat_anchor_share) else 0.0
        expected = lon_expected_offset(lon) if lon is not None else None

        activity_offset = None
        activity_margin = 0.0
        if total > 0:
            activity_offset, activity_margin = estimate_activity_offset(
                hist, lon=lon, full_range=full_range
            )

        if known_tz is not None:
            offset = int(known_tz)
            tz_source = "geo_city" if geo_source == "mentions" else "chat_anchor"
        elif lon is not None:
            offset = int(expected)
            tz_source = "geo_longitude"
        elif activity_offset is not None:
            offset = int(activity_offset)
            tz_source = "activity"
        else:
            offset = None
            tz_source = "none"

        if offset is not None:
            local_hist = shift_hist(hist, offset)
        else:
            local_hist = hist

        if total > 0 and offset is not None:
            sleep_start, _ = find_sleep_window(local_hist)
            sleep_end = (sleep_start + 7) % 24
            sleep_mid = (sleep_start + 3.5) % 24
            sleep_share = float(
                sum(local_hist[(sleep_start + i) % 24] for i in range(7)) / total
            )
        else:
            sleep_start = sleep_end = sleep_mid = None
            sleep_share = None

        def share(a: int, b: int) -> float:
            if total <= 0:
                return 0.0
            return float(sum(local_hist[a:b]) / total)

        local_peak = int(np.argmax(local_hist)) if total > 0 else None
        p = hist / total if total > 0 else np.zeros(24)
        entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum() / math.log(24))

        geo_delta = (
            circular_diff(offset, expected)
            if offset is not None and expected is not None else None
        )
        geo_status = status_from_delta(geo_delta)
        activity_delta = (
            circular_diff(activity_offset, offset)
            if activity_offset is not None and offset is not None else None
        )
        activity_status = status_from_delta(activity_delta)

        msg_score = min(1.0, math.log1p(n_messages) / math.log1p(100))
        day_score = min(1.0, math.log1p(active_days) / math.log1p(30))
        margin_score = min(1.0, max(0.0, activity_margin) * 10)
        clarity = 1.0 - sleep_share if sleep_share is not None else 0.0
        geo_score = {"match": 1.0, "near": 0.6, "conflict": 0.2}.get(geo_status, 0.5)

        if offset is None:
            confidence = 0.0
        elif tz_source == "geo_city":
            if geo_source == "mentions":
                confidence = 0.55 + 0.30 * min(1.0, geo_conf)
            else:
                confidence = 0.35 + 0.20 * min(1.0, chat_share)
            confidence += {"match": 0.05, "near": 0.0, "conflict": -0.10}.get(activity_status, 0.0)
        elif tz_source == "geo_longitude":
            confidence = 0.40 + (0.05 if activity_status == "match" else 0.0)
        else:
            confidence = (
                0.35 * msg_score
                + 0.20 * day_score
                + 0.20 * margin_score
                + 0.15 * clarity
                + 0.10 * geo_score
            )

        if offset is None:
            reliable = False
        elif tz_source == "geo_city" and geo_source == "mentions":
            reliable = geo_conf >= 0.35
        elif tz_source == "chat_anchor":
            reliable = chat_share >= 0.5
        elif tz_source == "geo_longitude":
            reliable = False
        else:
            reliable = (
                n_messages >= min_messages
                and active_days >= min_active_days
                and n_active_hours >= 8
                and sleep_share is not None
                and sleep_share <= 0.25
                and activity_margin >= 0.005
            )

        rows.append({
            "user_id": int(row.user_id),
            "tz_offset": offset,
            "tz_name": TZ_NAMES.get(offset) if offset is not None else None,
            "tz_source": tz_source,
            "tz_confidence": round(min(1.0, max(0.0, confidence)), 4),
            "tz_reliable": bool(reliable),
            "tz_activity_offset": activity_offset,
            "tz_activity_margin": round(activity_margin, 4),
            "activity_consistency": activity_status,
            "tz_geo_expected": expected,
            "tz_geo_delta": geo_delta,
            "tz_geo_status": geo_status,
            "sleep_start_local": sleep_start,
            "sleep_end_local": sleep_end,
            "sleep_mid_local": sleep_mid,
            "sleep_start_utc": (
                (sleep_start - offset) % 24
                if sleep_start is not None and offset is not None else None
            ),
            "sleep_end_utc": (
                (sleep_end - offset) % 24
                if sleep_end is not None and offset is not None else None
            ),
            "sleep_share": round(sleep_share, 4) if sleep_share is not None else None,
            "local_peak_hour": local_peak,
            "local_night_share": round(share(0, 6), 4),
            "local_morning_share": round(share(6, 12), 4),
            "local_day_share": round(share(12, 18), 4),
            "local_evening_share": round(share(18, 24), 4),
            "n_active_hours": n_active_hours,
            "hour_entropy": round(entropy, 4),
        })

    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=Path, default=DEFAULT_USERS)
    parser.add_argument("--geo", type=Path, default=DEFAULT_GEO)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--combined-out", type=Path, default=DEFAULT_COMBINED)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--min-messages", type=int, default=20)
    parser.add_argument("--min-active-days", type=int, default=5)
    parser.add_argument("--full-range", action="store_true",
                        help="искать все часовые пояса, не ограничиваясь долготой")
    args = parser.parse_args()

    for path in (args.users, args.geo):
        if not path.exists():
            print(f"Нет файла: {path}", file=sys.stderr)
            return 1

    users = pd.read_parquet(args.users)
    geo = pd.read_parquet(args.geo)
    time_df = build_time_profiles(
        users, geo,
        min_messages=args.min_messages,
        min_active_days=args.min_active_days,
        full_range=args.full_range,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    time_df.to_parquet(args.out, index=False, compression="zstd")

    combined = (
        users[users["keep"]]
        .merge(
            geo.drop(columns=["n_messages", "n_chats"], errors="ignore"),
            on="user_id", how="left",
        )
        .merge(time_df, on="user_id", how="left")
    )
    combined.to_parquet(args.combined_out, index=False, compression="zstd")

    reliable = time_df[time_df["tz_reliable"]]
    offset_counts = (
        reliable.dropna(subset=["tz_offset"])
        .groupby("tz_offset").size().sort_index().to_dict()
    )
    summary = {
        "users": int(len(time_df)),
        "tz_reliable": int(len(reliable)),
        "tz_reliable_share": round(len(reliable) / len(time_df), 4) if len(time_df) else 0,
        "mean_tz_confidence": round(float(time_df["tz_confidence"].mean()), 4) if len(time_df) else 0,
        "offset_counts_reliable": {int(k): int(v) for k, v in offset_counts.items()},
        "tz_source_counts": time_df["tz_source"].value_counts().to_dict(),
        "activity_consistency_counts": time_df["activity_consistency"].value_counts().to_dict(),
        "geo_status_counts": time_df["tz_geo_status"].value_counts().to_dict(),
        "with_geo": int(time_df["tz_geo_status"].isin(["match", "near", "conflict"]).sum()),
        "without_geo": int(time_df["tz_geo_status"].isin(["no_geo", "no_data"]).sum()),
        "output": str(args.out),
        "combined": str(args.combined_out),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"Временные профили: пользователей={len(time_df)}, "
        f"надёжный пояс={len(reliable)} ({summary['tz_reliable_share']:.1%})"
    )
    print(f"Источники пояса: {summary['tz_source_counts']}")
    print(f"Надёжные пояса: {summary['offset_counts_reliable']}")
    print(f"Сверка активности с гео: {summary['activity_consistency_counts']}")
    print(f"Средняя уверенность: {summary['mean_tz_confidence']}")
    print(f"Результат: {args.out}")
    print(f"Совмещённая таблица: {args.combined_out}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
