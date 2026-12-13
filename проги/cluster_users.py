"""Этап 4: кластеризация двумя независимыми алгоритмами.

place — география (DBSCAN / OPTICS / Agglomerative / KMeans / HDBSCAN)
time  — поведение и время (KMeans / GMM / Agglomerative / Spectral / OPTICS / HDBSCAN)

Примеры:
    python cluster_users.py --place-algo dbscan --place-eps-km 50 \
        --time-algo kmeans --time-k 5
    python cluster_users.py --place-algo agglomerative --place-k 6 \
        --time-algo gaussian_mixture --time-k 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from clustering_models import PLACE_ALGOS, TIME_ALGOS, fit_place, fit_time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "features" / "user_features_model.parquet"
DEFAULT_OUT = PROJECT_ROOT / "data" / "clusters" / "user_clusters.parquet"
DEFAULT_PROFILES = PROJECT_ROOT / "data" / "clusters" / "behavior_profiles.parquet"
DEFAULT_SUMMARY = PROJECT_ROOT / "data" / "clusters" / "cluster_summary.json"

BEHAVIOR_FEATURES = [
    "log_n_messages",
    "local_evening_share",
    "local_night_share",
    "weekend_share",
    "hour_entropy",
]


def name_geo_clusters(df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    names = {}
    for cluster in sorted(set(int(x) for x in labels)):
        if cluster == -2:
            names[cluster] = "без гео"
            continue
        if cluster == -1:
            names[cluster] = "шум"
            continue
        cities = df.loc[labels == cluster, "dominant_city"]
        cities = [str(x) for x in cities.dropna()]
        names[cluster] = (
            Counter(cities).most_common(1)[0][0] if cities else "без названия"
        )
    return names


def time_metrics(x: np.ndarray, labels: np.ndarray) -> dict:
    mask = labels >= 0
    valid = labels[mask]
    n_clusters = len(set(int(x) for x in valid))
    out = {"silhouette": None, "calinski_harabasz": None, "davies_bouldin": None}
    if n_clusters >= 2 and mask.sum() > n_clusters:
        out["silhouette"] = float(silhouette_score(x[mask], valid))
        out["calinski_harabasz"] = float(calinski_harabasz_score(x[mask], valid))
        out["davies_bouldin"] = float(davies_bouldin_score(x[mask], valid))
    return out


def place_metrics(df: pd.DataFrame, labels: np.ndarray) -> dict:
    mask = (labels >= 0) & df["geo_lat"].notna().to_numpy() & df["geo_lon"].notna().to_numpy()
    valid = labels[mask]
    n_clusters = len(set(int(x) for x in valid))
    out = {"silhouette": None}
    if n_clusters >= 2 and mask.sum() > n_clusters:
        coords = np.radians(df.loc[mask, ["geo_lat", "geo_lon"]].to_numpy(float))
        out["silhouette"] = float(
            silhouette_score(coords, valid, metric="haversine")
        )
    return out


def choose_time(
    x: np.ndarray,
    algo: str,
    params: dict,
    min_k: int,
    max_k: int,
) -> tuple[dict, list[dict]]:
    meta = TIME_ALGOS[algo]
    search = []
    if meta["uses_k"] and params.get("k") is None:
        for k in range(min_k, max_k + 1):
            local = {**params, "k": k}
            labels = fit_time(x, algo, local)
            metrics = time_metrics(x, labels)
            search.append({"k": k, "labels": labels, **metrics})
        candidate = max(
            search,
            key=lambda r: r["silhouette"] if r["silhouette"] is not None else -1,
        )
        return {**candidate, "algo": algo, "params": {**params, "k": candidate["k"]}}, search

    labels = fit_time(x, algo, params)
    metrics = time_metrics(x, labels)
    k = params.get("k")
    row = {"k": k, "labels": labels, **metrics}
    return {**row, "algo": algo, "params": params}, [row]


def name_behavior_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    features: list[str],
) -> tuple[dict[int, str], pd.DataFrame]:
    work = df.copy()
    work["behavior_cluster"] = labels
    global_mean = work[features].mean()
    global_std = work[features].std().replace(0, 1)

    rows = []
    names = {}
    used_names: set[str] = set()

    for cluster in sorted(set(int(x) for x in labels)):
        part = work[work["behavior_cluster"] == cluster]
        means = part[features].mean()
        z = (means - global_mean) / global_std

        if cluster == -1:
            name = "шум"
        elif means["local_night_share"] >= 0.45:
            name = "ночные («совы»)"
        elif means["weekend_share"] >= 0.55:
            name = "активные в выходные"
        elif means["log_n_messages"] >= (
            global_mean["log_n_messages"] + 0.8 * global_std["log_n_messages"]
        ):
            name = "ядро чата (активные весь день)"
        elif means["local_evening_share"] >= 0.55:
            name = "вечерние (будни)"
        else:
            name = "дневные (будни)"

        if name in used_names:
            name = f"{name} #{cluster}"
        used_names.add(name)
        names[cluster] = name

        row = {"behavior_cluster": cluster, "n_users": int(len(part))}
        row.update({f"mean_{f}": float(means[f]) for f in features})
        row.update({f"z_{f}": float(z[f]) for f in features})
        row["profile"] = name
        rows.append(row)

    return names, pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)

    parser.add_argument("--place-algo", choices=tuple(PLACE_ALGOS), default="dbscan")
    parser.add_argument("--place-eps-km", "--geo-eps-km", dest="place_eps_km",
                        type=float, default=50.0)
    parser.add_argument("--place-min-samples", "--geo-min-samples",
                        dest="place_min_samples", type=int, default=3)
    parser.add_argument("--place-k", type=int, default=6)
    parser.add_argument("--place-linkage", default="average")
    parser.add_argument("--place-min-cluster-size", type=int, default=3)

    parser.add_argument("--time-algo", choices=tuple(TIME_ALGOS), default="kmeans")
    parser.add_argument("--time-k", type=int, default=None)
    parser.add_argument("--time-min-k", "--min-k", dest="time_min_k", type=int, default=3)
    parser.add_argument("--time-max-k", "--max-k", dest="time_max_k", type=int, default=7)
    parser.add_argument("--time-min-samples", type=int, default=5)
    parser.add_argument("--time-covariance-type", default="full")
    parser.add_argument("--time-linkage", default="ward")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Нет файла: {args.input}", file=sys.stderr)
        return 1
    if args.time_min_k > args.time_max_k:
        print("time-min-k больше time-max-k", file=sys.stderr)
        return 1

    df = pd.read_parquet(args.input).reset_index(drop=True)
    x_raw = df[BEHAVIOR_FEATURES].fillna(df[BEHAVIOR_FEATURES].median())
    x = StandardScaler().fit_transform(x_raw)

    place_params = {
        "eps_km": args.place_eps_km,
        "min_samples": args.place_min_samples,
        "k": args.place_k,
        "linkage": args.place_linkage,
        "min_cluster_size": args.place_min_cluster_size,
        "random_state": args.random_state,
    }
    geo = fit_place(df, args.place_algo, place_params)
    geo[~df["has_geo"].to_numpy()] = -2
    geo_names = name_geo_clusters(df, geo)
    geo_metric = place_metrics(df, geo)

    time_params = {
        "k": args.time_k,
        "min_samples": args.time_min_samples,
        "covariance_type": args.time_covariance_type,
        "linkage": args.time_linkage,
        "random_state": args.random_state,
    }
    best_time, time_search = choose_time(
        x, args.time_algo, time_params, args.time_min_k, args.time_max_k
    )
    behavior = best_time["labels"]
    behavior_names, profiles = name_behavior_clusters(df, behavior, BEHAVIOR_FEATURES)

    pca = PCA(n_components=2, random_state=args.random_state)
    coords = pca.fit_transform(x)

    result = pd.DataFrame({
        "user_id": df["user_id"],
        "geo_cluster": geo.astype(int),
        "geo_cluster_name": [geo_names[int(x)] for x in geo],
        "behavior_cluster": behavior.astype(int),
        "behavior_cluster_name": [behavior_names[int(x)] for x in behavior],
        "combined_segment": [
            f"{geo_names[int(g)]} / {behavior_names[int(b)]}"
            for g, b in zip(geo, behavior)
        ],
        "pca_x": coords[:, 0],
        "pca_y": coords[:, 1],
        "dominant_city": df["dominant_city"],
        "tz_offset": df["tz_offset"],
        "tz_name": df["tz_name"],
        "n_messages": df["log_n_messages"].map(lambda v: int(round(math.expm1(v)))),
        "has_geo": df["has_geo"],
        "geo_is_personal": df["geo_is_personal"],
        "tz_reliable": df["tz_reliable"],
        "clustering_space": np.where(df["has_geo"], "place_time", "time_only"),
    })
    result["geo_cluster_size"] = result.groupby("geo_cluster")["user_id"].transform("size")
    result["behavior_cluster_size"] = result.groupby("behavior_cluster")["user_id"].transform("size")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.out, index=False, compression="zstd")
    profiles.to_parquet(args.profiles, index=False, compression="zstd")

    geo_sizes = result["geo_cluster"].value_counts().sort_index().to_dict()
    behavior_sizes = result["behavior_cluster"].value_counts().sort_index().to_dict()
    geo_table = []
    for cluster in sorted(set(int(x) for x in geo)):
        part = df[geo == cluster]
        geo_table.append({
            "cluster": cluster,
            "name": geo_names[int(cluster)],
            "n_users": int(len(part)),
            "mean_lat": float(part["geo_lat"].mean()) if part["geo_lat"].notna().any() else None,
            "mean_lon": float(part["geo_lon"].mean()) if part["geo_lon"].notna().any() else None,
            "top_cities": Counter(
                str(x) for x in part["dominant_city"].dropna()
            ).most_common(5),
        })

    summary = {
        "users": int(len(result)),
        "with_geo": int(df["has_geo"].sum()),
        "without_geo": int((~df["has_geo"]).sum()),
        "time_only_users": int((~df["has_geo"]).sum()),
        "place": {
            "algo": args.place_algo,
            "params": place_params,
            "silhouette": round(float(geo_metric["silhouette"]), 4)
            if geo_metric["silhouette"] is not None else None,
            "clusters": geo_table,
            "sizes": {int(k): int(v) for k, v in geo_sizes.items()},
            "noise": int((geo == -1).sum()),
        },
        "time": {
            "algo": args.time_algo,
            "params": best_time["params"],
            "k_chosen": best_time["k"],
            "silhouette": round(float(best_time["silhouette"]), 4)
            if best_time["silhouette"] is not None else None,
            "calinski_harabasz": round(float(best_time["calinski_harabasz"]), 2)
            if best_time["calinski_harabasz"] is not None else None,
            "davies_bouldin": round(float(best_time["davies_bouldin"]), 4)
            if best_time["davies_bouldin"] is not None else None,
            "k_search": [
                {
                    "k": r["k"],
                    "silhouette": round(float(r["silhouette"]), 4)
                    if r["silhouette"] is not None else None,
                    "calinski_harabasz": round(float(r["calinski_harabasz"]), 2)
                    if r["calinski_harabasz"] is not None else None,
                    "davies_bouldin": round(float(r["davies_bouldin"]), 4)
                    if r["davies_bouldin"] is not None else None,
                }
                for r in time_search
            ],
            "sizes": {int(k): int(v) for k, v in behavior_sizes.items()},
            "names": {int(k): v for k, v in behavior_names.items()},
        },
        "pca_explained_variance": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "output": str(args.out),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Пользователей: {len(result)}; с гео: {summary['with_geo']}")
    print(
        f"Place [{args.place_algo}]: clusters={len(set(geo)) - (1 if -2 in geo else 0)} "
        f"noise={int((geo == -1).sum())} silhouette={geo_metric['silhouette']}"
    )
    print(
        f"Time  [{args.time_algo}]: k={best_time['k']} "
        f"silhouette={best_time['silhouette']} sizes={summary['time']['sizes']}"
    )
    print(f"Названия времени: {behavior_names}")
    print(f"Результат: {args.out}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
