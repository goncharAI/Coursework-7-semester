"""Загрузка и проверка единого конфига пайплайна.

Конфиг лежит в config.yaml в корне проекта. Пути внутри конфига
трактуются относительно корня проекта, а не текущей папки запуска.

Пример:
    python pipeline_config.py
    python pipeline_config.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"

REQUIRED_SECTIONS = (
    "paths", "pipeline", "parse", "filter", "ner", "geocode",
    "user_geo", "user_time", "model", "cluster", "visualization",
)

REQUIRED_PATHS = (
    "dataset", "data", "db", "filtered", "ner", "geo",
    "features", "clusters", "visualizations", "validation_report",
)


def load_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else DEFAULT_CONFIG
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Конфиг не найден: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Корень config.yaml должен быть словарём")
    return data


def resolve(value: str | Path) -> Path:
    text = os.path.expandvars(str(value))
    path = Path(text)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def config_paths(cfg: dict) -> dict[str, Path]:
    paths = cfg.get("paths", {})
    return {key: resolve(paths[key]) for key in REQUIRED_PATHS if key in paths}


def get(cfg: dict, dotted: str, default=None):
    current = cfg
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def validate_config(cfg: dict) -> list[str]:
    errors = []
    for section in REQUIRED_SECTIONS:
        if section not in cfg:
            errors.append(f"нет секции {section}")

    paths = cfg.get("paths", {})
    if not isinstance(paths, dict):
        errors.append("paths должен быть словарём")
    else:
        for key in REQUIRED_PATHS:
            if key not in paths:
                errors.append(f"paths.{key} не задан")
    rps = get(cfg, "geocode.rps")
    if rps is not None and float(rps) > 1.0:
        errors.append("geocode.rps > 1.0 нарушает политику Nominatim")
    if "cluster" in cfg:
        place = cfg["cluster"].get("place")
        time_cfg = cfg["cluster"].get("time")
        if not isinstance(place, dict):
            errors.append("cluster.place не задан")
        elif not place.get("algo"):
            errors.append("cluster.place.algo не задан")
        if not isinstance(time_cfg, dict):
            errors.append("cluster.time не задан")
        else:
            if not time_cfg.get("algo"):
                errors.append("cluster.time.algo не задан")
            min_k = time_cfg.get("min_k")
            max_k = time_cfg.get("max_k")
            if min_k is not None and max_k is not None and int(min_k) > int(max_k):
                errors.append("cluster.time.min_k > cluster.time.max_k")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--json", action="store_true", help="вывести JSON")
    args = parser.parse_args()

    cfg = load_config(args.config)
    errors = validate_config(cfg)
    paths = config_paths(cfg)
    if args.json:
        print(json.dumps({
            "config": str(Path(args.config).resolve()),
            "paths": {k: str(v) for k, v in paths.items()},
            "errors": errors,
        }, ensure_ascii=False, indent=2))
    else:
        print(f"Конфиг: {Path(args.config).resolve()}")
        for key, path in paths.items():
            print(f"  {key:18} {path}")
        print(f"Секции: {', '.join(sorted(cfg.keys()))}")
        if errors:
            print("\nОшибки:")
            for error in errors:
                print(f"  - {error}")
        else:
            print("\nКонфиг валиден.")
    return 0 if not errors else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
