"""Streamlit-дашборд проекта.

Запуск:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent
DATA = PROJECT_ROOT / "data"
HOUR_COLS = [f"h{h:02d}" for h in range(24)]

st.set_page_config(
    page_title="Telegram: гео и время",
    page_icon="🌍",
    layout="wide",
)

sns.set_theme(style="whitegrid")


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    features = pd.read_parquet(DATA / "features" / "user_features.parquet")
    clusters = pd.read_parquet(DATA / "clusters" / "user_clusters.parquet")
    cluster_cols = [
        "user_id", "geo_cluster", "geo_cluster_name",
        "behavior_cluster", "behavior_cluster_name", "combined_segment",
        "pca_x", "pca_y", "geo_cluster_size", "behavior_cluster_size",
        "clustering_space",
    ]
    cluster_cols = [c for c in cluster_cols if c in clusters.columns]
    df = features.merge(clusters[cluster_cols], on="user_id", how="left")
    if "clustering_space" not in df.columns:
        df["clustering_space"] = np.where(df["has_geo"], "place_time", "time_only")
    df["geo_cluster_name"] = df["geo_cluster_name"].fillna("без гео")
    df["behavior_cluster_name"] = df["behavior_cluster_name"].fillna("—")
    df["dominant_city"] = df["dominant_city"].fillna("—")
    df["tz_name"] = df["tz_name"].fillna("—")
    return df


@st.cache_data(show_spinner=False)
def local_hour_table(df: pd.DataFrame) -> pd.DataFrame:
    h = df[HOUR_COLS].to_numpy(dtype=float)
    offsets = df["tz_offset"].fillna(0).astype(int).to_numpy()
    local = np.zeros_like(h)
    for i, offset in enumerate(offsets):
        local[i] = np.roll(h[i], int(offset))
    totals = local.sum(axis=1, keepdims=True)
    local = np.divide(local, totals, out=np.zeros_like(local), where=totals > 0)
    work = df[["user_id", "behavior_cluster_name"]].copy()
    for i, col in enumerate(HOUR_COLS):
        work[col] = local[:, i]
    table = work.groupby("behavior_cluster_name")[HOUR_COLS].mean() * 100
    return table


def folium_map(df: pd.DataFrame) -> folium.Map:
    data = df[df["has_geo"] & df["lat"].notna() & df["lon"].notna()].copy()
    center = [float(data["lat"].mean()), float(data["lon"].mean())] if len(data) else [55.0, 40.0]
    fmap = folium.Map(location=center, zoom_start=3, tiles="OpenStreetMap")

    names = sorted(data["geo_cluster_name"].astype(str).unique())
    palette = sns.color_palette("tab20", n_colors=max(len(names), 1)).as_hex()
    colors = {name: palette[i % len(palette)] for i, name in enumerate(names)}

    for row in data.itertuples():
        name = str(row.geo_cluster_name)
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=4,
            color=colors.get(name, "#777777"),
            fill=True,
            fill_opacity=0.75,
            weight=0,
            popup=(
                f"<b>user_id:</b> {int(row.user_id)}<br>"
                f"<b>город:</b> {row.dominant_city}<br>"
                f"<b>гео-кластер:</b> {name}<br>"
                f"<b>поведение:</b> {row.behavior_cluster_name}<br>"
                f"<b>сообщений:</b> {int(row.n_messages)}"
            ),
        ).add_to(fmap)

    legend = ["<div style='font-size:13px;line-height:1.35'>"]
    for name in names:
        legend.append(
            f"<span style='display:inline-block;width:11px;height:11px;"
            f"background:{colors[name]};margin-right:5px'></span>{name}<br>"
        )
    legend.append("</div>")
    fmap.get_root().html.add_child(folium.Element("".join(legend)))
    return fmap


def local_profile(row: pd.Series) -> pd.DataFrame:
    hist = np.array([float(row[c]) for c in HOUR_COLS], dtype=float)
    offset = int(row["tz_offset"]) if pd.notna(row["tz_offset"]) else 0
    local = np.roll(hist, offset)
    total = local.sum()
    if total:
        local = local / total * 100
    return pd.DataFrame({"час": range(24), "активность, %": local})


def main() -> None:
    for path in [
        DATA / "features" / "user_features.parquet",
        DATA / "clusters" / "user_clusters.parquet",
    ]:
        if not path.exists():
            st.error(f"Нет файла: {path}. Сначала запусти пайплайн.")
            st.stop()

    df = load_data()

    st.sidebar.title("Фильтры")
    geo_mode = st.sidebar.radio(
        "Гео", ["Все", "С гео", "Без гео"], horizontal=False
    )
    city_options = sorted(df.loc[df["dominant_city"] != "—", "dominant_city"].unique())
    selected_cities = st.sidebar.multiselect("Города", city_options)
    behavior_options = sorted(df["behavior_cluster_name"].unique())
    selected_behavior = st.sidebar.multiselect("Поведенческие кластеры", behavior_options)
    tz_options = sorted(df.loc[df["tz_name"] != "—", "tz_name"].unique())
    selected_tz = st.sidebar.multiselect("Часовые пояса", tz_options)
    geo_options = sorted(df["geo_cluster_name"].unique())
    selected_geo = st.sidebar.multiselect("Гео-кластеры", geo_options)
    min_messages = st.sidebar.slider(
        "Минимум сообщений", 1, int(df["n_messages"].max()), 1
    )
    user_query = st.sidebar.text_input("Поиск по user_id")

    view = df.copy()
    if geo_mode == "С гео":
        view = view[view["has_geo"]]
    elif geo_mode == "Без гео":
        view = view[~view["has_geo"]]
    if selected_cities:
        view = view[view["dominant_city"].isin(selected_cities)]
    if selected_behavior:
        view = view[view["behavior_cluster_name"].isin(selected_behavior)]
    if selected_tz:
        view = view[view["tz_name"].isin(selected_tz)]
    if selected_geo:
        view = view[view["geo_cluster_name"].isin(selected_geo)]
    view = view[view["n_messages"] >= min_messages]
    if user_query.strip():
        view = view[view["user_id"].astype(str).str.contains(user_query.strip())]

    st.title("Telegram: география и время")
    st.caption(
        "Пилот: 10 чатов. Пользователи без гео участвуют только во временной "
        "кластеризации (geo_cluster = −2)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Пользователей в выборке", len(view))
    c2.metric("С гео", int(view["has_geo"].sum()))
    c3.metric("Без гео", int((~view["has_geo"]).sum()))
    c4.metric("Надёжный часовой пояс", int(view["tz_reliable"].sum()))

    tab_overview, tab_map, tab_clusters, tab_users, tab_about = st.tabs(
        ["Обзор", "Карта", "Кластеры", "Пользователь", "О данных"]
    )

    with tab_overview:
        left, right = st.columns(2)
        with left:
            st.subheader("Гео-кластеры")
            geo_counts = view["geo_cluster_name"].value_counts().sort_values()
            if len(geo_counts):
                st.bar_chart(geo_counts)
            else:
                st.info("Нет данных под фильтром.")
        with right:
            st.subheader("Поведенческие кластеры")
            beh_counts = view["behavior_cluster_name"].value_counts().sort_values()
            if len(beh_counts):
                st.bar_chart(beh_counts)
            else:
                st.info("Нет данных под фильтром.")

        st.subheader("Топ combined-сегментов")
        segments = view["combined_segment"].value_counts().head(15).sort_values()
        if len(segments):
            st.bar_chart(segments)
        else:
            st.info("Нет данных под фильтром.")

        st.subheader("Пользователи без гео")
        no_geo = view[~view["has_geo"]]
        st.write(
            f"{len(no_geo)} пользователей. Для них гео-кластер не назначается: "
            "они кластеризуются только по времени и поведению."
        )
        if len(no_geo):
            st.dataframe(
                no_geo[[
                    "user_id", "behavior_cluster_name", "tz_name",
                    "local_night_share", "local_evening_share", "n_messages",
                ]].head(50),
                width="stretch",
                hide_index=True,
            )

    with tab_map:
        st.subheader("Карта гео-кластеров")
        if (~view["has_geo"]).any():
            st.caption(f"На карте нет {int((~view['has_geo']).sum())} пользователей без гео.")
        if view["has_geo"].any():
            fmap = folium_map(view)
            components.html(fmap._repr_html_(), height=620)
        else:
            st.info("В выборке нет пользователей с координатами.")

    with tab_clusters:
        st.subheader("PCA поведенческих кластеров")
        pca = view.dropna(subset=["pca_x", "pca_y"])[
            ["pca_x", "pca_y", "behavior_cluster_name"]
        ]
        if len(pca):
            st.scatter_chart(
                pca, x="pca_x", y="pca_y", color="behavior_cluster_name",
                height=480,
            )
        else:
            st.info("Нет данных под фильтром.")

        st.subheader("Локальная активность по часам")
        table = local_hour_table(df)
        if len(table):
            fig, ax = plt.subplots(figsize=(14, 4.5))
            sns.heatmap(
                table, cmap="mako", ax=ax,
                xticklabels=[f"{i:02d}" for i in range(24)],
                yticklabels=table.index,
                cbar_kws={"label": "% активности"},
            )
            ax.set_xlabel("Локальный час")
            ax.set_ylabel("Поведенческий кластер")
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        st.caption(
            "Локальное время = UTC + tz_offset. Для 81 пользователя без гео "
            "пояс взят из активности и может быть ненадёжным."
        )

    with tab_users:
        st.subheader("Карточка пользователя")
        if view.empty:
            st.info("Нет пользователей под фильтром.")
        else:
            ids = sorted(int(x) for x in view["user_id"].unique())
            default = ids[0] if user_query.strip() not in ids else int(user_query.strip())
            user_id = st.selectbox(
                "user_id", ids,
                index=ids.index(default) if default in ids else 0,
            )
            row = view[view["user_id"] == user_id].iloc[0]

            a, b, c, d = st.columns(4)
            a.metric("Город", row["dominant_city"])
            b.metric("Гео", row["geo_precision"])
            c.metric("Часовой пояс", row["tz_name"])
            d.metric("Сообщений", int(row["n_messages"]))

            st.write(
                f"**Гео-кластер:** {row['geo_cluster_name']}  \n"
                f"**Поведенческий кластер:** {row['behavior_cluster_name']}  \n"
                f"**Combined:** {row['combined_segment']}  \n"
                f"**Источник гео:** {row['geo_source']}, "
                f"уверенность {row['geo_confidence']:.2f}  \n"
                f"**Источник пояса:** {row['tz_source']}, "
                f"уверенность {row['tz_confidence']:.2f}"
            )

            if not bool(row["has_geo"]):
                st.warning(
                    "У пользователя нет гео. Он не получает гео-кластер "
                    "и участвует только во временной кластеризации."
                )

            st.subheader("Локальный суточный профиль")
            st.bar_chart(local_profile(row).set_index("час"))

            try:
                top = json.loads(row["top_cities_json"]) if row["top_cities_json"] else []
            except Exception:
                top = []
            if top:
                st.subheader("Топ городов пользователя")
                st.dataframe(pd.DataFrame(top), width="stretch", hide_index=True)

    with tab_about:
        st.subheader("Что важно знать")
        st.markdown(
            """
- Данные: 10 русскоязычных Telegram-чатов, 938 пользователей после фильтрации.
- Гео: 398 пользователей с личными упоминаниями, 459 — fallback на город чата, 81 — без гео.
- Пользователи без гео **не получают гео-кластер**: `geo_cluster = -2`, `clustering_space = time_only`.
- Часовой пояс для большинства взят из города/долготы; оценка по активности смещена.
- Поведенческая кластеризация: 5 кластеров, Silhouette ≈ 0.37.
- Локальные заведения Nominatim покрывает плохо.
            """
        )
        st.caption("Геокодирование: © OpenStreetMap contributors, ODbL 1.0.")


if __name__ == "__main__":
    main()
