"""Быстрая проверка языка Telegram-чатов перед парсингом.

Читает только начало каждого JSON (до N текстовых сообщений), поэтому
не тратит время на файлы в сотни мегабайт. Результат — CSV-отчёт.

Использование:
    python check_language.py
    python check_language.py --max-texts 1000 --top 40
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import ijson

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "Датасет" / "telegram"
DEFAULT_OUT = PROJECT_ROOT / "data" / "language_report.csv"

CYR_RE = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґЎўЂђЋћЉљЊњЏџЈјЃѓЌќЅѕ]")
LAT_RE = re.compile(r"[A-Za-z]")
TOKEN_RE = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґЎўЂђЋћЉљЊњЏџЈјЃѓЌќЅѕ]+")

RU_CORE = "ыэё"
UKR_SPEC = "іїєґ"
BEL_SPEC = "ў"
SRP_SPEC = "ђћљњџјѓќѕ"

RU_STOP = set("""
что это как он она они ты мы вы его ее их был была было быть все ещё еще
только уже очень можно нужно да нет привет когда где почему кто чем так вот
тут там сейчас сегодня вчера завтра спасибо пожалуйста меня тебя нам вам себя
себе есть был буду будешь будет были один одна одно этот эта эти тот та те
потому поэтому если или но а же ли бы для при про без через после перед между
""".split())

UK_STOP = set("""
що це як він вона вони ти ми ви його її їх був була було бути всі ще тільки
вже дуже можна потрібно так ні привіт коли де чому хто чим ось тут там зараз
сьогодні вчора завтра дякую мене тебе нам вам себе собі є буду будеш буде були
один одна одне цей ця ці той та ті тому якщо або але а ж чи б для при про без
через після перед між
""".split())

BE_STOP = set("""
што гэта як ён яна яны ты мы вы яго яе іх быў была было быць усе яшчэ толькі
ужо вельмі можна трэба так не прывітанне калі дзе чаму хто чым вось тут там
зараз сёння учора заўтра дзякуй мяне цябе нам вам сябе сабе ёсць буду будзеш
будзе былі адзін адна адно гэты гэтая гэтыя той та тыя таму калі або але а ж
ці б для пры пра без праз пасля перад паміж
""".split())


def sample_texts(path: Path, max_texts: int, max_messages: int) -> tuple[list[str], int]:
    texts: list[str] = []
    seen = 0
    with path.open("r", encoding="utf-8") as f:
        for msg in ijson.items(f, "item"):
            seen += 1
            text = msg.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
            if len(texts) >= max_texts or seen >= max_messages:
                break
    return texts, seen


def analyze(texts: list[str]) -> dict:
    joined = " ".join(texts)
    lower = joined.lower()
    cyr = len(CYR_RE.findall(lower))
    lat = len(LAT_RE.findall(lower))
    letters = cyr + lat
    tokens = TOKEN_RE.findall(lower)
    n_tokens = len(tokens)

    def ratio(part: int, whole: int) -> float:
        return part / whole if whole else 0.0

    ru_core = sum(lower.count(c) for c in RU_CORE)
    ukr_spec = sum(lower.count(c) for c in UKR_SPEC)
    bel_spec = sum(lower.count(c) for c in BEL_SPEC)
    srp_spec = sum(lower.count(c) for c in SRP_SPEC)

    ru_stop = sum(1 for t in tokens if t in RU_STOP)
    uk_stop = sum(1 for t in tokens if t in UK_STOP)
    be_stop = sum(1 for t in tokens if t in BE_STOP)

    cyr_ratio = ratio(cyr, letters)
    ru_core_ratio = ratio(ru_core, cyr)
    ukr_ratio = ratio(ukr_spec, cyr)
    bel_ratio = ratio(bel_spec, cyr)
    srp_ratio = ratio(srp_spec, cyr)
    ru_stop_ratio = ratio(ru_stop, n_tokens)
    uk_stop_ratio = ratio(uk_stop, n_tokens)
    be_stop_ratio = ratio(be_stop, n_tokens)

    if n_tokens < 20 or letters < 200:
        label = "too-little-data"
    elif cyr_ratio < 0.3:
        label = "non-cyrillic"
    elif ukr_ratio > 0.0007 or uk_stop_ratio > max(0.03, ru_stop_ratio * 1.5):
        label = "uk"
    elif bel_ratio > 0.0003 or be_stop_ratio > max(0.02, ru_stop_ratio * 1.2):
        label = "be"
    elif srp_ratio > 0.0005:
        label = "sr"
    elif ru_core_ratio > 0.0015 and ru_stop_ratio > 0.01:
        label = "ru"
    elif cyr_ratio > 0.7:
        label = "cyrillic-other"
    else:
        label = "mixed"

    ru_score = ratio(ru_stop, ru_stop + uk_stop + be_stop + 1) * cyr_ratio
    return {
        "label": label,
        "ru_score": round(ru_score, 4),
        "cyr_ratio": round(cyr_ratio, 4),
        "ru_core_ratio": round(ru_core_ratio, 4),
        "ukr_ratio": round(ukr_ratio, 4),
        "bel_ratio": round(bel_ratio, 4),
        "ru_stop_ratio": round(ru_stop_ratio, 4),
        "uk_stop_ratio": round(uk_stop_ratio, 4),
        "be_stop_ratio": round(be_stop_ratio, 4),
        "tokens": n_tokens,
        "letters": letters,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-texts", type=int, default=800)
    parser.add_argument("--max-messages", type=int, default=20_000)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()

    files = sorted(args.dataset.glob("*.json"))
    rows: list[dict] = []
    for i, path in enumerate(files, 1):
        size_mb = path.stat().st_size / 1024 / 1024
        try:
            texts, seen = sample_texts(path, args.max_texts, args.max_messages)
            stats = analyze(texts)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i}/{len(files)}] {path.name}: ОШИБКА {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            continue
        rows.append({
            "file": path.name,
            "size_mb": round(size_mb, 2),
            "messages_scanned": seen,
            "texts_sampled": len(texts),
            **stats,
        })
        if i % 25 == 0:
            print(f"  обработано {i}/{len(files)}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print("Языки:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    russian = sorted(
        (r for r in rows if r["label"] == "ru"),
        key=lambda r: (r["ru_score"], r["size_mb"]),
        reverse=True,
    )
    print(f"\nРусские файлы (топ {args.top} по уверенности):")
    print(f"{'file':38} {'MB':>7} {'ru_score':>8} {'cyr':>5} {'ru_core':>7} {'ukr':>6}")
    for r in russian[: args.top]:
        print(
            f"{r['file']:38} {r['size_mb']:7.2f} {r['ru_score']:8.3f} "
            f"{r['cyr_ratio']:5.2f} {r['ru_core_ratio']:7.3f} {r['ukr_ratio']:6.4f}"
        )
    print(f"\nОтчёт: {args.out}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
