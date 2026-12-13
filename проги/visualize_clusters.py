"""Визуализация результатов кластеризации.

Строит:
  - интерактивную карту гео-кластеров (Folium);
  - статичную карту гео-кластеров;
  - PCA-разброс поведенческих кластеров;
  - тепловую карту локальной активности по часам;
  - распределение часовых поясов;
  - размеры кластеров и топ combined-сегментов.

Результат: data/visualizations/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLUSTERS = PROJECT_ROOT / "data" / "clusters" / "user_clusters.parquet"
DEFAULT_FEATURES = PROJECT_ROOT / "data" / "features" / "user_features.parquet"
DEFAULT_OUT = PROJECT_ROOT / "data" / "visualizations"

HOUR_COLS = [f"h{h:02d}" for h in range(24)]
sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams["figure.dpi"] = 140


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def geo_map(clusters: pd.DataFrame, features: pd.DataFrame, out_dir: Path) -> str:
    data = clusters.merge(
        features[["user_id", "lat", "lon"]], on="user_id", how="left"
    )
    data = data[data["lat"].notna() & data["lon"].notna()].copy()
    if data.empty:
        return ""

    names = sorted(data["geo_cluster_name"].astype(str).unique())
    palette = sns.color_palette("tab20", n_colors=max(len(names), 1)).as_hex()
    colors = {name: palette[i % len(palette)] for i, name in enumerate(names)}

    center = [float(data["lat"].mean()), float(data["lon"].mean())]
    fmap = folium.Map(location=center, zoom_start=3, tiles="OpenStreetMap")
    for row in data.itertuples():
        name = str(row.geo_cluster_name)
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=3.5,
            color=colors.get(name, "#888888"),
            fill=True,
            fill_opacity=0.7,
            weight=0,
            popup=(
                f"user_id: {int(row.user_id)}<br>"
                f"город: {row.dominant_city or '—'}<br>"
                f"гео-кластер: {name}<br>"
                f"сообщений: {int(row.n_messages)}"
            ),
        ).add_to(fmap)

    legend = ["<div style='font-size:14px; line-height:1.4'>"]
    for name in names:
        legend.append(
            f"<span style='display:inline-block;width:12px;height:12px;"
            f"background:{colors[name]};margin-right:6px'></span>{name}<br>"
        )
    legend.append("</div>")
    fmap.get_root().html.add_child(folium.Element("".join(legend)))
    path = out_dir / "geo_clusters_map.html"
    fmap.save(str(path))
    return str(path)


def static_geo_map(clusters: pd.DataFrame, features: pd.DataFrame, out_dir: Path) -> str:
    data = clusters.merge(
        features[["user_id", "lat", "lon"]], on="user_id", how="left"
    )
    data = data[data["lat"].notna() & data["lon"].notna()].copy()
    if data.empty:
        return ""

    names = sorted(data["geo_cluster_name"].astype(str).unique())
    palette = sns.color_palette("tab20", n_colors=max(len(names), 1)).as_hex()
    colors = {name: palette[i % len(palette)] for i, name in enumerate(names)}

    fig, ax = plt.subplots(figsize=(14, 7))
    for name in names:
        part = data[data["geo_cluster_name"].astype(str) == name]
        ax.scatter(
            part["lon"], part["lat"],
            s=12 + np.log1p(part["n_messages"]) * 5,
            alpha=0.65, color=colors[name], label=f"{name} ({len(part)})",
            edgecolors="none",
        )
    offsets = {
        "пенза": (-6, 10),
        "саратов": (-10, -12),
        "самара": (18, 6),
        "шум": (18, -10),
        "волгоград": (0, -12),
        "уфа": (10, 8),
    }
    for name in names:
        if name == "шум":
            continue
        part = data[data["geo_cluster_name"].astype(str) == name]
        if len(part) < 3:
            continue
        dx, dy = offsets.get(name, (0, 6))
        ax.annotate(
            name, (part["lon"].mean(), part["lat"].mean()),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=9, weight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
        )
    ax.set_xlabel("Долгота")
    ax.set_ylabel("Широта")
    ax.set_title("Гео-кластеры пользователей (DBSCAN, 50 км)")
    ax.legend(loc="lower left", fontsize=8, frameon=True, ncol=2)
    ax.grid(alpha=0.25)
    path = out_dir / "geo_clusters_map.png"
    save(fig, path)
    return str(path)


def behavior_pca(clusters: pd.DataFrame, out_dir: Path) -> str:
    data = clusters.dropna(subset=["pca_x", "pca_y"]).copy()
    names = sorted(data["behavior_cluster_name"].astype(str).unique())
    palette = sns.color_palette("tab10", n_colors=max(len(names), 1)).as_hex()
    colors = {name: palette[i % len(palette)] for i, name in enumerate(names)}

    fig, ax = plt.subplots(figsize=(11, 7))
    for name in names:
        part = data[data["behavior_cluster_name"].astype(str) == name]
        ax.scatter(
            part["pca_x"], part["pca_y"],
            s=10 + np.log1p(part["n_messages"]) * 4,
            alpha=0.65, color=colors[name],
            label=f"{name} ({len(part)})", edgecolors="none",
        )
    for name in names:
        part = data[data["behavior_cluster_name"].astype(str) == name]
        ax.annotate(
            name, (part["pca_x"].mean(), part["pca_y"].mean()),
            fontsize=8, weight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.75),
        )
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Поведенческие кластеры (KMeans, PCA)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    path = out_dir / "behavior_clusters_pca.png"
    save(fig, path)
    return str(path)


def local_hour_heatmap(clusters: pd.DataFrame, features: pd.DataFrame, out_dir: Path) -> str:
    h = features[HOUR_COLS].to_numpy(dtype=float)
    offsets = features["tz_offset"].fillna(0).astype(int).to_numpy()
    local = np.zeros_like(h)
    for i, offset in enumerate(offsets):
        local[i] = np.roll(h[i], int(offset))
    totals = local.sum(axis=1, keepdims=True)
    local = np.divide(local, totals, out=np.zeros_like(local), where=totals > 0)

    prof = features[["user_id"]].copy()
    prof[HOUR_COLS] = local
    prof = prof.merge(
        clusters[["user_id", "behavior_cluster_name"]], on="user_id", how="left"
    )
    table = prof.groupby("behavior_cluster_name")[HOUR_COLS].mean() * 100

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(
        table, cmap="mako", ax=ax, cbar_kws={"label": "% активности"},
        xticklabels=[f"{i:02d}" for i in range(24)],
        yticklabels=table.index,
    )
    ax.set_xlabel("Локальный час")
    ax.set_ylabel("Поведенческий кластер")
    ax.set_title("Средний суточный профиль по локальному времени")
    path = out_dir / "local_hour_heatmap.png"
    save(fig, path)
    return str(path)


def timezone_bar(clusters: pd.DataFrame, out_dir: Path) -> str:
    data = clusters.dropna(subset=["tz_name"]).copy()
    counts = data["tz_name"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(counts.index, counts.values, color="#4c72b0")
    ax.set_xlabel("Пользователей")
    ax.set_title("Распределение по часовым поясам")
    for i, value in enumerate(counts.values):
        ax.text(value + 3, i, str(value), va="center", fontsize=8)
    path = out_dir / "timezone_distribution.png"
    save(fig, path)
    return str(path)


def cluster_sizes(clusters: pd.DataFrame, out_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    geo = clusters["geo_cluster_name"].value_counts().sort_values()
    beh = clusters["behavior_cluster_name"].value_counts().sort_values()
    axes[0].barh(geo.index, geo.values, color="#55a868")
    axes[0].set_title("Гео-кластеры")
    axes[0].set_xlabel("Пользователей")
    axes[1].barh(beh.index, beh.values, color="#c44e52")
    axes[1].set_title("Поведенческие кластеры")
    axes[1].set_xlabel("Пользователей")
    fig.tight_layout(pad=2.0)
    path = out_dir / "cluster_sizes.png"
    save(fig, path)
    return str(path)


def combined_segments(clusters: pd.DataFrame, out_dir: Path, top: int) -> str:
    counts = clusters["combined_segment"].value_counts().head(top).sort_values()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(counts.index, counts.values, color="#8172b2")
    ax.set_xlabel("Пользователей")
    ax.set_title(f"Топ-{top} combined-сегментов")
    path = out_dir / "combined_segments.png"
    save(fig, path)
    return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=Path, default=DEFAULT_CLUSTERS)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top-segments", type=int, default=15)
    args = parser.parse_args()

    for path in (args.clusters, args.features):
        if not path.exists():
            print(f"Нет файла: {path}", file=sys.stderr)
            return 1

    clusters = pd.read_parquet(args.clusters)
    features = pd.read_parquet(args.features)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for name, fn in [
        ("geo_map_html", lambda: geo_map(clusters, features, args.out_dir)),
        ("geo_map_png", lambda: static_geo_map(clusters, features, args.out_dir)),
        ("behavior_pca", lambda: behavior_pca(clusters, args.out_dir)),
        ("local_hour_heatmap", lambda: local_hour_heatmap(clusters, features, args.out_dir)),
        ("timezone", lambda: timezone_bar(clusters, args.out_dir)),
        ("cluster_sizes", lambda: cluster_sizes(clusters, args.out_dir)),
        ("combined_segments", lambda: combined_segments(clusters, args.out_dir, args.top_segments)),
    ]:
        path = fn()
        if path:
            files.append({"name": name, "path": path})

    summary = {
        "users": int(len(clusters)),
        "with_geo": int(clusters["has_geo"].sum()),
        "geo_clusters": int(clusters["geo_cluster"].nunique()),
        "behavior_clusters": int(clusters["behavior_cluster"].nunique()),
        "files": files,
    }
    (args.out_dir / "visualization_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Готово. Файлов: {len(files)}; папка: {args.out_dir}")
    for f in files:
        print(" ", f["path"])
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
