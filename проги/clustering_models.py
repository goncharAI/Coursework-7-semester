"""Реестры алгоритмов для двух независимых пространств.

place — географические координаты, расстояние haversine.
time  — стандартизованные поведенческие признаки, евклидово расстояние.

Алгоритмы не взаимозаменяемы: у них разные входы, метрики и параметры.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.cluster import (
    DBSCAN,
    OPTICS,
    AgglomerativeClustering,
    KMeans,
    SpectralClustering,
)
from sklearn.mixture import GaussianMixture

try:  # HDBSCAN необязателен
    import hdbscan  # type: ignore
    HDBSCAN_AVAILABLE = True
except Exception:  # noqa: BLE001
    hdbscan = None
    HDBSCAN_AVAILABLE = False

EARTH_RADIUS_KM = 6371.0088

PLACE_ALGOS: dict[str, dict] = {
    "dbscan": {"label": "DBSCAN", "uses_k": False},
    "optics": {"label": "OPTICS", "uses_k": False},
    "agglomerative": {"label": "Agglomerative", "uses_k": True},
    "kmeans": {"label": "KMeans (3D)", "uses_k": True},
    "hdbscan": {"label": "HDBSCAN", "uses_k": False},
}

TIME_ALGOS: dict[str, dict] = {
    "kmeans": {"label": "KMeans", "uses_k": True},
    "gaussian_mixture": {"label": "GaussianMixture", "uses_k": True},
    "agglomerative": {"label": "Agglomerative", "uses_k": True},
    "spectral": {"label": "SpectralClustering", "uses_k": True},
    "optics": {"label": "OPTICS", "uses_k": False},
    "hdbscan": {"label": "HDBSCAN", "uses_k": False},
}


def haversine_matrix(lat_rad: np.ndarray, lon_rad: np.ndarray) -> np.ndarray:
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :])
        * np.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _unit_vectors(lat_rad: np.ndarray, lon_rad: np.ndarray) -> np.ndarray:
    return np.column_stack([
        np.cos(lat_rad) * np.cos(lon_rad),
        np.cos(lat_rad) * np.sin(lon_rad),
        np.sin(lat_rad),
    ])


def fit_place(df: pd.DataFrame, algo: str, params: dict) -> np.ndarray:
    """Кластеризация по координатам. Возвращает метки длиной len(df), -1 для шума."""
    if algo not in PLACE_ALGOS:
        raise ValueError(f"Неизвестный place-алгоритм: {algo}")
    meta = PLACE_ALGOS[algo]
    if algo == "hdbscan" and not HDBSCAN_AVAILABLE:
        raise RuntimeError("hdbscan не установлен: pip install hdbscan")

    labels = np.full(len(df), -1, dtype=int)
    mask = df["geo_lat"].notna() & df["geo_lon"].notna()
    if mask.sum() < 2:
        return labels

    lat = np.radians(df.loc[mask, "geo_lat"].to_numpy(float))
    lon = np.radians(df.loc[mask, "geo_lon"].to_numpy(float))
    coords = np.column_stack([lat, lon])

    eps_km = float(params.get("eps_km", 50.0))
    min_samples = int(params.get("min_samples", 3))
    k = int(params.get("k", 6))
    linkage = str(params.get("linkage", "average"))
    random_state = int(params.get("random_state", 42))

    if algo == "dbscan":
        model = DBSCAN(
            eps=eps_km / EARTH_RADIUS_KM,
            min_samples=min_samples,
            metric="haversine",
            algorithm="ball_tree",
        )
        labels[mask] = model.fit_predict(coords)

    elif algo == "optics":
        model = OPTICS(
            min_samples=min_samples,
            max_eps=eps_km / EARTH_RADIUS_KM,
            metric="haversine",
            algorithm="ball_tree",
            cluster_method="xi",
        )
        labels[mask] = model.fit_predict(coords)

    elif algo == "agglomerative":
        distance = haversine_matrix(lat, lon)
        if linkage == "ward":
            linkage = "average"  # ward несовместим с precomputed
        model = AgglomerativeClustering(
            n_clusters=max(2, k),
            metric="precomputed",
            linkage=linkage,
        )
        labels[mask] = model.fit_predict(distance)

    elif algo == "kmeans":
        model = KMeans(
            n_clusters=max(2, k), random_state=random_state, n_init=30
        )
        labels[mask] = model.fit_predict(_unit_vectors(lat, lon))

    elif algo == "hdbscan":
        model = hdbscan.HDBSCAN(  # type: ignore[union-attr]
            min_cluster_size=max(2, min_samples),
            metric="haversine",
        )
        labels[mask] = model.fit_predict(coords)

    return labels


def fit_time(x: np.ndarray, algo: str, params: dict) -> np.ndarray:
    """Кластеризация по поведенческим признакам. -1 — шум, если алгоритм умеет."""
    if algo not in TIME_ALGOS:
        raise ValueError(f"Неизвестный time-алгоритм: {algo}")
    meta = TIME_ALGOS[algo]
    if algo == "hdbscan" and not HDBSCAN_AVAILABLE:
        raise RuntimeError("hdbscan не установлен: pip install hdbscan")

    k = params.get("k")
    if meta["uses_k"] and k is None:
        raise ValueError(f"{algo} требует параметр k")
    k = int(k) if k is not None else None
    random_state = int(params.get("random_state", 42))
    min_samples = int(params.get("min_samples", 5))
    linkage = str(params.get("linkage", "ward"))
    covariance_type = str(params.get("covariance_type", "full"))

    if algo == "kmeans":
        model = KMeans(n_clusters=k, random_state=random_state, n_init=30)
        return model.fit_predict(x)

    if algo == "gaussian_mixture":
        model = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=random_state,
            n_init=5,
        )
        return model.fit_predict(x)

    if algo == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        return model.fit_predict(x)

    if algo == "spectral":
        model = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            n_neighbors=10,
            assign_labels="kmeans",
            random_state=random_state,
        )
        return model.fit_predict(x)

    if algo == "optics":
        model = OPTICS(min_samples=min_samples, cluster_method="xi")
        return model.fit_predict(x)

    if algo == "hdbscan":
        model = hdbscan.HDBSCAN(  # type: ignore[union-attr]
            min_cluster_size=max(2, min_samples),
            metric="euclidean",
        )
        return model.fit_predict(x)

    raise ValueError(f"Неизвестный time-алгоритм: {algo}")
