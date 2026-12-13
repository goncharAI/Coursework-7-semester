"""Оркестратор пайплайна: запускает этапы по единому config.yaml.

Примеры:
    python run_pipeline.py --list
    python run_pipeline.py --dry-run
    python run_pipeline.py --only validate
    python run_pipeline.py --from ner --to clusters
    python run_pipeline.py --force --only ner
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from pipeline_config import config_paths, get, load_config, validate_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT_ROOT / "проги"
STAGES = [
    "parse", "filter", "ner", "geo", "user_geo",
    "user_time", "model", "clusters", "visualize", "validate",
]


def add(cmd: list[str], flag: str, value) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        if value:
            cmd.append(flag)
        return
    cmd.extend([flag, str(value)])


def build_stage(stage: str, cfg: dict, paths: dict[str, Path], force: bool) -> list[str]:
    py = sys.executable
    cmd = [py]
    p = paths

    if stage == "parse":
        cmd.append(str(SCRIPTS / "parse_dataset.py"))
        add(cmd, "--dataset", p["dataset"])
        add(cmd, "--db", p["db"])
        add(cmd, "--all", bool(get(cfg, "parse.all", False)))
        files = get(cfg, "parse.files", []) or []
        if files:
            cmd.append("--inputs")
            for name in files:
                path = Path(name)
                cmd.append(str(path if path.is_absolute() else p["dataset"] / path))
        elif not get(cfg, "parse.all", False):
            input_name = get(cfg, "parse.input", "")
            if input_name:
                add(cmd, "--input", p["dataset"] / input_name)
        add(cmd, "--limit", get(cfg, "parse.limit"))
        add(cmd, "--replace", bool(get(cfg, "parse.replace", False)) or force)

    elif stage == "filter":
        cmd.append(str(SCRIPTS / "filter_dataset.py"))
        add(cmd, "--db", p["db"])
        add(cmd, "--output-dir", p["filtered"])
        add(cmd, "--min-messages", get(cfg, "filter.min_messages"))
        add(cmd, "--min-chat-messages", get(cfg, "filter.min_chat_messages"))
        add(cmd, "--min-date", get(cfg, "filter.min_date"))
        add(cmd, "--max-date", get(cfg, "filter.max_date"))
        add(cmd, "--keep-service", bool(get(cfg, "filter.keep_service", False)))
        add(cmd, "--bot-filter", get(cfg, "filter.bot_filter"))
        add(cmd, "--bot-min-messages", get(cfg, "filter.bot_min_messages"))
        add(cmd, "--max-url-ratio", get(cfg, "filter.max_url_ratio"))
        add(cmd, "--min-unique-ratio", get(cfg, "filter.min_unique_ratio"))
        add(cmd, "--ner-min-chars", get(cfg, "filter.ner_min_chars"))
        add(cmd, "--chunk-size", get(cfg, "filter.chunk_size"))
        add(cmd, "--compression", get(cfg, "filter.compression"))

    elif stage == "ner":
        cmd.append(str(SCRIPTS / "ner_extract.py"))
        add(cmd, "--input", p["filtered"] / "messages_for_ner.parquet")
        add(cmd, "--out-dir", p["ner"])
        add(cmd, "--cache", p["ner"] / "ner_cache.sqlite")
        add(cmd, "--batch-size", get(cfg, "ner.batch_size"))
        add(cmd, "--min-entity-len", get(cfg, "ner.min_entity_len"))
        add(cmd, "--refresh", bool(get(cfg, "ner.refresh", False)) or force)

    elif stage == "geo":
        cmd.append(str(SCRIPTS / "geocode_entities.py"))
        add(cmd, "--entities", p["ner"] / "entities.parquet")
        add(cmd, "--mentions", p["ner"] / "mentions.parquet")
        add(cmd, "--out-dir", p["geo"])
        add(cmd, "--cache", p["geo"] / "geocode_cache.sqlite")
        add(cmd, "--min-mentions", get(cfg, "geocode.min_mentions"))
        add(cmd, "--anchor-min-mentions", get(cfg, "geocode.anchor_min_mentions"))
        add(cmd, "--anchor-min-share", get(cfg, "geocode.anchor_min_share"))
        add(cmd, "--local-countrycodes", get(cfg, "geocode.local_countrycodes"))
        add(cmd, "--min-importance", get(cfg, "geocode.min_importance"))
        add(cmd, "--rps", get(cfg, "geocode.rps"))
        add(cmd, "--timeout", get(cfg, "geocode.timeout"))
        add(cmd, "--retries", get(cfg, "geocode.retries"))
        add(cmd, "--contact", get(cfg, "geocode.contact") or None)
        add(cmd, "--max-tasks", get(cfg, "geocode.max_tasks"))
        add(cmd, "--refresh-cache", bool(get(cfg, "geocode.refresh_cache", False)) or force)
        add(cmd, "--retry-failed", bool(get(cfg, "geocode.retry_failed", False)))

    elif stage == "user_geo":
        cmd.append(str(SCRIPTS / "build_user_geo.py"))
        add(cmd, "--users", p["filtered"] / "users.parquet")
        add(cmd, "--mentions", p["geo"] / "mentions_geo.parquet")
        add(cmd, "--geocodes", p["geo"] / "geocodes.parquet")
        add(cmd, "--anchors", p["geo"] / "anchors.parquet")
        add(cmd, "--messages", p["filtered"] / "messages_kept.parquet")
        add(cmd, "--out", p["features"] / "user_geo.parquet")
        add(cmd, "--summary", p["features"] / "user_geo_summary.json")
        add(cmd, "--top-n", get(cfg, "user_geo.top_n"))
        add(cmd, "--radius-quantile", get(cfg, "user_geo.radius_quantile"))

    elif stage == "user_time":
        cmd.append(str(SCRIPTS / "build_user_time.py"))
        add(cmd, "--users", p["filtered"] / "users.parquet")
        add(cmd, "--geo", p["features"] / "user_geo.parquet")
        add(cmd, "--out", p["features"] / "user_time.parquet")
        add(cmd, "--combined-out", p["features"] / "user_features.parquet")
        add(cmd, "--summary", p["features"] / "user_time_summary.json")
        add(cmd, "--min-messages", get(cfg, "user_time.min_messages"))
        add(cmd, "--min-active-days", get(cfg, "user_time.min_active_days"))
        add(cmd, "--full-range", bool(get(cfg, "user_time.full_range", False)))

    elif stage == "model":
        cmd.append(str(SCRIPTS / "build_model_features.py"))

    elif stage == "clusters":
        cmd.append(str(SCRIPTS / "cluster_users.py"))
        add(cmd, "--input", p["features"] / "user_features_model.parquet")
        add(cmd, "--out", p["clusters"] / "user_clusters.parquet")
        add(cmd, "--profiles", p["clusters"] / "behavior_profiles.parquet")
        add(cmd, "--summary", p["clusters"] / "cluster_summary.json")
        add(cmd, "--place-algo", get(cfg, "cluster.place.algo"))
        add(cmd, "--place-eps-km", get(cfg, "cluster.place.eps_km"))
        add(cmd, "--place-min-samples", get(cfg, "cluster.place.min_samples"))
        add(cmd, "--place-k", get(cfg, "cluster.place.k"))
        add(cmd, "--place-linkage", get(cfg, "cluster.place.linkage"))
        add(cmd, "--place-min-cluster-size", get(cfg, "cluster.place.min_cluster_size"))
        add(cmd, "--time-algo", get(cfg, "cluster.time.algo"))
        add(cmd, "--time-k", get(cfg, "cluster.time.k"))
        add(cmd, "--time-min-k", get(cfg, "cluster.time.min_k"))
        add(cmd, "--time-max-k", get(cfg, "cluster.time.max_k"))
        add(cmd, "--time-min-samples", get(cfg, "cluster.time.min_samples"))
        add(cmd, "--time-covariance-type", get(cfg, "cluster.time.covariance_type"))
        add(cmd, "--time-linkage", get(cfg, "cluster.time.linkage"))
        add(cmd, "--random-state", get(cfg, "cluster.random_state"))

    elif stage == "visualize":
        cmd.append(str(SCRIPTS / "visualize_clusters.py"))
        add(cmd, "--clusters", p["clusters"] / "user_clusters.parquet")
        add(cmd, "--features", p["features"] / "user_features.parquet")
        add(cmd, "--out-dir", p["visualizations"])
        add(cmd, "--top-segments", get(cfg, "visualization.top_segments"))

    elif stage == "validate":
        cmd.append(str(SCRIPTS / "validate_data.py"))
        add(cmd, "--data-dir", p["data"])
        add(cmd, "--json-out", p["validation_report"])

    else:
        raise ValueError(f"Неизвестный этап: {stage}")

    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--only", choices=STAGES, action="append",
                        help="выполнить только указанные этапы (можно несколько раз)")
    parser.add_argument("--from", dest="from_stage", choices=STAGES)
    parser.add_argument("--to", dest="to_stage", choices=STAGES)
    parser.add_argument("--force", action="store_true",
                        help="пересчитать этапы заново, где это поддерживается")
    parser.add_argument("--dry-run", action="store_true",
                        help="только показать команды, ничего не запускать")
    parser.add_argument("--list", action="store_true", help="показать этапы")
    args = parser.parse_args()

    if args.list:
        for i, stage in enumerate(STAGES, 1):
            print(f"{i}. {stage}")
        return 0

    cfg = load_config(args.config)
    errors = validate_config(cfg)
    if errors:
        print("Ошибки конфига:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    paths = config_paths(cfg)
    stages = list(STAGES)
    if not get(cfg, "pipeline.include_parse", False) and not args.only:
        stages = [s for s in stages if s != "parse"]
    if args.only:
        stages = [s for s in stages if s in args.only]
    if args.from_stage:
        start = STAGES.index(args.from_stage)
        stages = [s for s in stages if STAGES.index(s) >= start]
    if args.to_stage:
        end = STAGES.index(args.to_stage)
        stages = [s for s in stages if STAGES.index(s) <= end]

    if not stages:
        print("Нет этапов для запуска", file=sys.stderr)
        return 1

    print(f"Конфиг: {Path(args.config).resolve()}")
    print(f"Этапы: {', '.join(stages)}")
    failed = 0
    for stage in stages:
        cmd = build_stage(stage, cfg, paths, args.force)
        print(f"\n[{stage}]")
        print("  " + " ".join(cmd))
        if args.dry_run:
            continue
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        if result.returncode != 0:
            print(f"Этап {stage} завершился с кодом {result.returncode}", file=sys.stderr)
            failed += 1
            break
    if args.dry_run:
        print("\nDry-run: команды не выполнялись.")
    elif failed == 0:
        print("\nПайплайн завершён без ошибок.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
