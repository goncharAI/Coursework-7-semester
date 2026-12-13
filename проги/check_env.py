"""Проверка окружения перед запуском пайплайна.

Скрипт сверяет установленные пакеты с requirements.txt: наличие модуля,
имя дистрибутива и точную версию. Дополнительно проверяются Python,
опциональные пакеты и наличие ключевых артефактов данных.

Запуск:
    python проги/check_env.py
    python проги/check_env.py --strict
    python проги/check_env.py --deps-only
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"

# Пакеты, у которых имя модуля не совпадает с именем дистрибутива.
IMPORT_OVERRIDES = {
    "scikit-learn": "sklearn",
    "pyyaml": "yaml",
}

OPTIONAL = [
    ("hdbscan", "hdbscan"),
]

DATA = [
    "config.yaml",
    "data/telegram.db",
    "data/filtered/users.parquet",
    "data/filtered/messages_for_ner.parquet",
    "data/ner/entities.parquet",
    "data/geo/geocodes.parquet",
    "data/features/user_features.parquet",
    "data/clusters/user_clusters.parquet",
]

# Имя пакета, оператор сравнения и версия: "pandas==3.0.2".
REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"\s*(?P<spec>==|~=|>=|<=|!=|>|<)?\s*"
    r"(?P<version>[^\s;#]+)?"
)


def import_name(distribution: str) -> str:
    """Возвращает имя импортируемого модуля для имени дистрибутива."""
    return IMPORT_OVERRIDES.get(
        distribution.lower(),
        distribution.replace("-", "_").lower(),
    )


def parse_requirements(path: Path) -> list[tuple[str, str | None, str | None]]:
    """Разбирает requirements.txt в список (пакет, оператор, версия).

    Поддерживаются простые строки без extras, URL и маркеров окружения;
    комментарии и пустые строки пропускаются.
    """
    if not path.exists():
        return []

    requirements: list[tuple[str, str | None, str | None]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = REQUIREMENT_RE.match(line)
        if not match:
            continue

        name = match.group("name")
        spec = match.group("spec")
        version = match.group("version") or None
        # Версию сверяем только для точного закрепления "==".
        if spec != "==":
            version = None
        requirements.append((name, spec, version))
    return requirements


def check_package(distribution: str) -> tuple[str, str]:
    """Проверяет импорт и метаданные пакета.

    Возвращает пару (статус, пояснение), где статус — "OK", "НЕТ" или "ВЕРС".
    """
    module = import_name(distribution)
    try:
        importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001
        return "НЕТ", f"модуль '{module}' не импортируется ({type(exc).__name__})"

    try:
        installed = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "НЕТ", "модуль импортируется, но пакет не найден в metadata"

    return "OK", installed


def versions_equal(installed: str, required: str) -> bool:
    """Сравнивает версии как строки, при наличии packaging — как версии."""
    if installed == required:
        return True
    try:
        from packaging.version import Version

        return Version(installed) == Version(required)
    except Exception:  # noqa: BLE001
        return False


def check_requirements() -> int:
    """Проверяет зависимости из requirements.txt. Возвращает число ошибок."""
    errors = 0
    print("Зависимости (requirements.txt):")

    if not REQUIREMENTS_FILE.exists():
        print(f"  ОШИБКА: не найден {REQUIREMENTS_FILE.name}")
        return 1

    requirements = parse_requirements(REQUIREMENTS_FILE)
    if not requirements:
        print(f"  ОШИБКА: в {REQUIREMENTS_FILE.name} не найдено зависимостей")
        return 1

    for distribution, spec, required_version in requirements:
        status, info = check_package(distribution)
        if status != "OK":
            print(f"  [{status:4}] {distribution:16} {info}")
            errors += 1
            continue

        if required_version and not versions_equal(info, required_version):
            print(
                f"  [ВЕРС] {distribution:16} "
                f"установлено {info}, требуется {required_version}"
            )
            errors += 1
        else:
            spec_text = f"{spec}{required_version}" if required_version else ""
            suffix = f" ({spec_text})" if spec_text else ""
            print(f"  [OK  ] {distribution:16} {info}{suffix}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="считать отсутствие артефактов данных ошибкой",
    )
    parser.add_argument(
        "--deps-only",
        action="store_true",
        help="проверять только Python и зависимости, без артефактов данных",
    )
    args = parser.parse_args()

    errors = 0
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info < (3, 12):
        print("  ОШИБКА: нужен Python 3.12+")
        errors += 1
    else:
        print("  OK")

    print()
    errors += check_requirements()

    print("\nОпциональные:")
    for module, package in OPTIONAL:
        ok, info = check_package(package)
        print(f"  [{'OK' if ok == 'OK' else '—':3}] {package:14} {info}")
        if ok != "OK":
            print("         (не обязателен; нужен только для --place-algo/--time-algo hdbscan)")

    if not args.deps_only:
        print("\nАртефакты:")
        for rel in DATA:
            path = PROJECT_ROOT / rel
            exists = path.exists()
            print(f"  [{'OK' if exists else 'НЕТ':3}] {rel}")
            if not exists:
                if args.strict:
                    errors += 1
                else:
                    print("         (появится после соответствующего этапа)")

    if errors == 0:
        print("\nИтог: OK")
        return 0

    print(f"\nИтог: ошибок: {errors}")
    print(
        "Установите зависимости: "
        f"{sys.executable} -m pip install -r {REQUIREMENTS_FILE.name}"
    )
    return 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
