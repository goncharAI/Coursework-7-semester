"""Сборка гео-профиля пользователя из результатов NER + Nominatim.

Для каждого оставленного пользователя считает:
  - доминирующий город;
  - медианные координаты (устойчивы к одиночным выбросам);
  - радиус разброса;
  - уверенность;
  - fallback на город-якорь чата, если личных гео-упоминаний нет.

Результат:
    data/features/user_geo.parquet
    data/features/user_geo_summary.json

Пример:
    python build_user_geo.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_USERS = PROJECT_ROOT / "data" / "filtered" / "users.parquet"
DEFAULT_MENTIONS = PROJECT_ROOT / "data" / "geo" / "mentions_geo.parquet"
DEFAULT_GEOCODES = PROJECT_ROOT / "data" / "geo" / "geocodes.parquet"
DEFAULT_ANCHORS = PROJECT_ROOT / "data" / "geo" / "anchors.parquet"
DEFAULT_MESSAGES = PROJECT_ROOT / "data" / "filtered" / "messages_kept.parquet"
DEFAULT_OUT = PROJECT_ROOT / "data" / "features" / "user_geo.parquet"
DEFAULT_SUMMARY = PROJECT_ROOT / "data" / "features" / "user_geo_summary.json"

REGION_ADDRESSTYPES = {"state", "region", "province", "county", "peninsula"}
SCOPE_WEIGHTS = {"city": 1.0, "local": 0.5, "region": 0.2}
EARTH_RADIUS_KM = 6371.0088

CITY_ALIASES = {
    "сталинград": "волгоград",
    "ленинград": "санкт-петербург",
    "петербург": "санкт-петербург",
    "питер": "санкт-петербург",
    "спб": "санкт-петербург",
    "мск": "москва",
    "самар": "самара",
}


def norm(value: str) -> str:
    text = str(value or "").lower().replace("ё", "е").strip()
    return CITY_ALIASES.get(text, text)


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, a)))


def weighted_quantile(values, weights, q: float) -> float | None:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return None
    values, weights = values[mask], weights[mask]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    if cumulative[-1] <= 0:
        return None
    idx = int(np.searchsorted(cumulative, cumulative[-1] * q, side="left"))
    return float(values[min(idx, len(values) - 1)])


def build_lookups(geocodes: pd.DataFrame):
    geo = geocodes.copy()
    geo["addresstype"] = geo["addresstype"].fillna("")
    geo = geo[
        (geo["status"] == "ok")
        & geo["lat"].notna()
        & geo["lon"].notna()
    ]
    geo["key"] = geo["entity_normal"].map(norm)

    city = geo[
        (geo["scope"] == "city")
        & ~geo["addresstype"].isin(REGION_ADDRESSTYPES)
    ].sort_values(["n_mentions", "importance"], ascending=False)
    city = city.drop_duplicates("key")

    region = geo[
        (geo["scope"] == "region")
        | ((geo["scope"] == "city") & geo["addresstype"].isin(REGION_ADDRESSTYPES))
    ].sort_values(["n_mentions", "importance"], ascending=False)
    region = region.drop_duplicates("key")

    def to_map(df: pd.DataFrame) -> dict:
        return {
            row.key: {
                "lat": float(row.lat),
                "lon": float(row.lon),
                "display_name": str(row.display_name),
                "country_code": str(row.country_code or ""),
                "importance": float(row.importance) if pd.notna(row.importance) else None,
            }
            for row in df.itertuples()
        }

    return to_map(city), to_map(region)


def build_chat_fallback(
    messages: pd.DataFrame,
    anchors: pd.DataFrame,
    user_ids: set[int],
) -> dict[int, dict]:
    msgs = messages[messages["user_id"].isin(user_ids)][["user_id", "chat_id"]].copy()
    if msgs.empty:
        return {}
    total = msgs.groupby("user_id").size().rename("total_msgs").reset_index()
    counts = (
        msgs.groupby(["user_id", "chat_id"]).size()
        .rename("n_user_msgs").reset_index()
    )
    chat_anchor = anchors[anchors["level"] == "chat"][["id", "anchor", "share"]].copy()
    chat_anchor = chat_anchor.rename(columns={"id": "chat_id"})
    chat_anchor["chat_id"] = chat_anchor["chat_id"].astype(str)
    counts["chat_id"] = counts["chat_id"].astype(str)

    joined = counts.merge(chat_anchor, on="chat_id", how="inner")
    if joined.empty:
        return {}
    joined["anchor_weight"] = joined["n_user_msgs"] * joined["share"]
    grouped = (
        joined.groupby(["user_id", "anchor"])
        .agg(
            n_user_msgs=("n_user_msgs", "sum"),
            anchor_weight=("anchor_weight", "sum"),
            anchor_share=("share", "max"),
        )
        .reset_index()
        .merge(total, on="user_id", how="left")
    )
    grouped["chat_anchor_share"] = grouped["n_user_msgs"] / grouped["total_msgs"].clip(lower=1)
    grouped = grouped.sort_values(
        ["user_id", "anchor_weight"], ascending=[True, False]
    ).drop_duplicates("user_id")

    return {
        int(row.user_id): {
            "anchor": str(row.anchor),
            "share": float(row.chat_anchor_share),
            "anchor_share": float(row.anchor_share),
            "messages": int(row.n_user_msgs),
        }
        for row in grouped.itertuples()
    }


def point_for_key(
    key: str,
    city_map: dict,
    region_map: dict,
    rows: pd.DataFrame,
) -> dict | None:
    if key in city_map:
        return city_map[key]
    if key in region_map:
        return region_map[key]
    part = rows[rows["place_key"] == key]
    if part.empty or part["lat"].notna().sum() == 0:
        return None
    lat = float(np.median(part["lat"].dropna()))
    lon = float(np.median(part["lon"].dropna()))
    return {
        "lat": lat,
        "lon": lon,
        "display_name": str(part["display_name"].iloc[0]),
        "country_code": str(part["country_code"].iloc[0] or ""),
        "importance": None,
    }


def build_profiles(
    users: pd.DataFrame,
    mentions: pd.DataFrame,
    city_map: dict,
    region_map: dict,
    chat_fallback: dict,
    *,
    top_n: int,
    radius_quantile: float,
) -> pd.DataFrame:
    user_ids = set(int(x) for x in users["user_id"])
    m = mentions[
        (mentions["status"] == "ok")
        & mentions["lat"].notna()
        & mentions["lon"].notna()
        & mentions["user_id"].isin(user_ids)
    ].copy()
    m["addresstype"] = m["addresstype"].fillna("")
    m["scope_eff"] = m["scope"]

    to_region = (m["scope_eff"] == "city") & m["addresstype"].isin(REGION_ADDRESSTYPES)
    m.loc[to_region, "scope_eff"] = "region"

    m["place_key"] = np.where(
        m["scope_eff"] == "local",
        m["anchor"].map(norm),
        m["entity_normal"].map(norm),
    )
    m["weight"] = m["scope_eff"].map(SCOPE_WEIGHTS).fillna(0.2)

    grouped = {int(uid): part for uid, part in m.groupby("user_id")}
    rows = []

    for user in users.itertuples():
        uid = int(user.user_id)
        part = grouped.get(uid)
        chat = chat_fallback.get(uid)
        chat_anchor = chat["anchor"] if chat else None
        chat_share = float(chat["share"]) if chat else 0.0

        base = {
            "user_id": uid,
            "n_messages": int(user.n_messages),
            "n_chats": int(user.n_chats),
            "chat_anchor": chat_anchor,
            "chat_anchor_share": chat_share if chat else 0.0,
        }

        if part is None or part.empty:
            coords = city_map.get(norm(chat_anchor)) if chat_anchor else None
            if coords:
                anchor_quality = chat.get("anchor_share", 0.0) if chat else 0.0
                confidence = 0.2 * min(1.0, chat_share) * min(1.0, anchor_quality * 3)
                rows.append({
                    **base,
                    "n_geo_mentions": 0,
                    "n_geo_messages": 0,
                    "n_geo_chats": 0,
                    "n_cities": 0,
                    "dominant_city": norm(chat_anchor),
                    "dominant_share": None,
                    "dominant_source": "chat_anchor",
                    "lat": coords["lat"],
                    "lon": coords["lon"],
                    "median_lat": coords["lat"],
                    "median_lon": coords["lon"],
                    "radius_km": 0.0,
                    "country_code": coords["country_code"],
                    "geo_precision": "chat_anchor",
                    "geo_source": "chat_anchor",
                    "geo_confidence": round(confidence, 4),
                    "has_geo": True,
                    "top_cities_json": "[]",
                })
            else:
                rows.append({
                    **base,
                    "n_geo_mentions": 0,
                    "n_geo_messages": 0,
                    "n_geo_chats": 0,
                    "n_cities": 0,
                    "dominant_city": None,
                    "dominant_share": None,
                    "dominant_source": "none",
                    "lat": None,
                    "lon": None,
                    "median_lat": None,
                    "median_lon": None,
                    "radius_km": None,
                    "country_code": None,
                    "geo_precision": "none",
                    "geo_source": "none",
                    "geo_confidence": 0.0,
                    "has_geo": False,
                    "top_cities_json": "[]",
                })
            continue

        city_scores: dict[str, dict] = defaultdict(
            lambda: {"weight": 0.0, "city": 0.0, "local": 0.0}
        )
        region_scores: dict[str, float] = defaultdict(float)

        for row in part.itertuples():
            key = str(row.place_key or "")
            if not key:
                continue
            weight = float(row.weight)
            if row.scope_eff in {"city", "local"}:
                item = city_scores[key]
                item["weight"] += weight
                item["city" if row.scope_eff == "city" else "local"] += weight
            elif row.scope_eff == "region":
                region_scores[key] += weight

        total_weight = sum(x["weight"] for x in city_scores.values()) + sum(
            region_scores.values()
        )
        dominant_city = None
        dominant_weight = 0.0
        precision = "none"
        dominant_source = "none"

        if city_scores:
            dominant_city, item = max(
                city_scores.items(), key=lambda kv: kv[1]["weight"]
            )
            dominant_weight = item["weight"]
            precision = "city" if item["city"] > 0 else "local_anchor"
            dominant_source = "city_mention" if item["city"] > 0 else "local_anchor"
        elif region_scores:
            dominant_city, dominant_weight = max(
                region_scores.items(), key=lambda kv: kv[1]
            )
            precision = "region"
            dominant_source = "region"

        lat = weighted_quantile(part["lat"], part["weight"], 0.5)
        lon = weighted_quantile(part["lon"], part["weight"], 0.5)
        radius = None
        if lat is not None and lon is not None:
            distances = [
                haversine(lat, lon, float(r.lat), float(r.lon))
                for r in part.itertuples()
            ]
            radius = weighted_quantile(distances, part["weight"], radius_quantile)

        point = (
            point_for_key(dominant_city, city_map, region_map, part)
            if dominant_city
            else None
        )
        primary_lat = point["lat"] if point else lat
        primary_lon = point["lon"] if point else lon

        dominant_share = (
            dominant_weight / total_weight if total_weight and dominant_weight else None
        )
        mention_score = min(1.0, math.log1p(len(part)) / math.log1p(20))
        chat_score = min(1.0, part["chat_id"].nunique() / 2)
        confidence = 0.45 * mention_score + 0.35 * (dominant_share or 0) + 0.20 * chat_score
        if precision == "region":
            confidence *= 0.7
        elif precision == "local_anchor":
            confidence *= 0.85

        top_places = []
        for key, item in sorted(
            city_scores.items(), key=lambda kv: kv[1]["weight"], reverse=True
        )[:top_n]:
            p = point_for_key(key, city_map, region_map, part)
            top_places.append({
                "city": key,
                "weight": round(item["weight"], 3),
                "share": round(item["weight"] / total_weight, 4) if total_weight else 0,
                "source": "city" if item["city"] > 0 else "local_anchor",
                "lat": p["lat"] if p else None,
                "lon": p["lon"] if p else None,
            })

        rows.append({
            **base,
            "n_geo_mentions": int(len(part)),
            "n_geo_messages": int(
                part[["chat_id", "message_id"]].drop_duplicates().shape[0]
            ),
            "n_geo_chats": int(part["chat_id"].nunique()),
            "n_cities": len(city_scores),
            "dominant_city": dominant_city,
            "dominant_share": round(dominant_share, 4) if dominant_share else None,
            "dominant_source": dominant_source,
            "lat": primary_lat,
            "lon": primary_lon,
            "median_lat": lat,
            "median_lon": lon,
            "radius_km": round(radius, 1) if radius is not None else None,
            "country_code": point["country_code"] if point else str(part["country_code"].iloc[0] or ""),
            "geo_precision": precision,
            "geo_source": "mentions",
            "geo_confidence": round(min(1.0, max(0.0, confidence)), 4),
            "has_geo": primary_lat is not None and primary_lon is not None,
            "top_cities_json": json.dumps(top_places, ensure_ascii=False),
        })

    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=Path, default=DEFAULT_USERS)
    parser.add_argument("--mentions", type=Path, default=DEFAULT_MENTIONS)
    parser.add_argument("--geocodes", type=Path, default=DEFAULT_GEOCODES)
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--messages", type=Path, default=DEFAULT_MESSAGES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--radius-quantile", type=float, default=0.75)
    args = parser.parse_args()

    for path in [args.users, args.mentions, args.geocodes, args.anchors, args.messages]:
        if not path.exists():
            print(f"Нет файла: {path}", file=sys.stderr)
            return 1

    users_all = pd.read_parquet(args.users)
    users = users_all[users_all["keep"]].copy()
    mentions = pd.read_parquet(args.mentions)
    geocodes = pd.read_parquet(args.geocodes)
    anchors = pd.read_parquet(args.anchors)
    messages = pd.read_parquet(
        args.messages, columns=["chat_id", "user_id"]
    )

    extra_cols = [
        c for c in ("addresstype", "scope", "anchor") if c not in mentions.columns
    ]
    mentions = mentions.merge(
        geocodes[["task_key", *extra_cols]], on="task_key", how="left"
    )
    city_map, region_map = build_lookups(geocodes)
    chat_fallback = build_chat_fallback(
        messages, anchors, set(int(x) for x in users["user_id"])
    )

    profiles = build_profiles(
        users, mentions, city_map, region_map, chat_fallback,
        top_n=args.top_n, radius_quantile=args.radius_quantile,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    profiles.to_parquet(args.out, index=False, compression="zstd")

    personal = profiles[profiles["geo_source"] == "mentions"]
    fallback = profiles[profiles["geo_source"] == "chat_anchor"]
    precision_counts = profiles["geo_precision"].value_counts().to_dict()
    top_cities = (
        personal.dropna(subset=["dominant_city"])
        .groupby("dominant_city")
        .size()
        .sort_values(ascending=False)
        .head(20)
        .to_dict()
    )

    summary = {
        "users_total_in_db": int(len(users_all)),
        "users_kept": int(len(users)),
        "with_personal_geo": int(len(personal)),
        "with_chat_anchor": int(len(fallback)),
        "without_geo": int((~profiles["has_geo"]).sum()),
        "personal_geo_share": round(len(personal) / len(users), 4) if len(users) else 0,
        "any_geo_share": round(profiles["has_geo"].mean(), 4) if len(users) else 0,
        "precision": precision_counts,
        "mean_geo_confidence": round(float(profiles["geo_confidence"].mean()), 4) if len(profiles) else 0,
        "top_dominant_cities": {str(k): int(v) for k, v in top_cities.items()},
        "output": str(args.out),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"Гео-профили: пользователей={len(profiles)}, "
        f"личная гео={len(personal)}, fallback чата={len(fallback)}, "
        f"без гео={summary['without_geo']}"
    )
    print(f"Точность: {precision_counts}")
    print(f"Средняя уверенность: {summary['mean_geo_confidence']}")
    print(f"Результат: {args.out}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
