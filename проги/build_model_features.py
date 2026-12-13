"""Компактная матрица признаков для кластеризации (без коллинеарных дублей).

Из user_features.parquet оставляет только 8 ортогональных числовых признаков:
  - 3 пространственно-временных (geo_lat, geo_lon, tz_offset);
  - 5 поведенческих (log_n_messages, local_evening_share, local_night_share,
    weekend_share, hour_entropy).

Результат:
    data/features/user_features_model.parquet
    data/features/feature_dictionary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT = PROJECT_ROOT / "data" / "features" / "user_features.parquet"
OUTPUT = PROJECT_ROOT / "data" / "features" / "user_features_model.parquet"
DICTIONARY = PROJECT_ROOT / "data" / "features" / "feature_dictionary.json"

FEATURES = {
    "log_n_messages": "log1p общего числа сообщений (объём активности)",
    "local_evening_share": "доля активности вечером (18:00–24:00 локального времени)",
    "local_night_share": "доля активности ночью (00:00–06:00 локального времени)",
    "weekend_share": "доля сообщений в выходные дни (суббота и воскресенье)",
    "hour_entropy": "энтропия Шеннона суточного профиля (равномерность общения по часам)",
    "tz_offset": "часовой пояс пользователя (часы от UTC)",
    "geo_lat": "широта доминирующего города",
    "geo_lon": "долгота доминирующего города",
}

CATEGORICAL = {
    "dominant_city": "основной город (для интерпретации кластеров)",
    "geo_precision": "точность гео: city/local_anchor/region/chat_anchor/none",
    "tz_source": "источник пояса: geo_city/chat_anchor/geo_longitude/activity",
    "tz_name": "человекочитаемое имя часового пояса",
}

FLAGS = {
    "has_geo": "есть ли координаты",
    "geo_is_personal": "гео получено из личных упоминаний, а не из чата",
    "tz_reliable": "достаточно ли данных для надёжного часового пояса",
}


def main() -> int:
    if not INPUT.exists():
        print(f"Нет файла: {INPUT}", file=sys.stderr)
        return 1

    df = pd.read_parquet(INPUT)
    out = pd.DataFrame({"user_id": df["user_id"]})

    # 5 ортогональных поведенческих и временных признаков
    out["log_n_messages"] = np.log1p(df["n_messages"].fillna(0))
    out["local_evening_share"] = df["local_evening_share"].fillna(0.0)
    out["local_night_share"] = df["local_night_share"].fillna(0.0)
    out["weekend_share"] = df["weekend_share"].fillna(0.0)
    out["hour_entropy"] = df["hour_entropy"].fillna(0.0)

    # 3 пространственно-временных признака
    out["tz_offset"] = df["tz_offset"]
    out["geo_lat"] = df["lat"]
    out["geo_lon"] = df["lon"]

    # Служебные флаги и категории для интерпретации
    out["has_geo"] = df["has_geo"].astype(bool)
    out["geo_is_personal"] = df["geo_source"].eq("mentions")
    out["tz_reliable"] = df["tz_reliable"].astype(bool)
    out["dominant_city"] = df["dominant_city"]
    out["geo_precision"] = df["geo_precision"]
    out["tz_source"] = df["tz_source"]
    out["tz_name"] = df["tz_name"]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUTPUT, index=False, compression="zstd")

    dictionary = {
        "n_rows": int(len(out)),
        "n_columns": int(len(out.columns)),
        "numeric_features": FEATURES,
        "categorical_features": CATEGORICAL,
        "flags": FLAGS,
    }
    DICTIONARY.write_text(
        json.dumps(dictionary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Модельная таблица: {len(out)} строк × {len(out.columns)} колонок")
    print(f"Числовых признаков: {len(FEATURES)} ({', '.join(FEATURES.keys())})")
    print(f"Результат: {OUTPUT}")
    print(f"Словарь: {DICTIONARY}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
