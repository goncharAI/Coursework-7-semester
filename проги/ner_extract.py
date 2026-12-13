"""Этап 2, шаг 1: извлечение географических сущностей через Natasha.

Что делает:
  1. читает data/filtered/messages_for_ner.parquet;
  2. считает хэш каждого уникального текста и кэширует результат в SQLite,
     чтобы повторный запуск не прогонял Natasha заново;
  3. прогоняет тексты через Segmenter + NewsNERTagger (LOC, ORG);
  4. лемматизирует найденные названия через MorphVocab;
  5. сохраняет упоминания и агрегированный список уникальных сущностей.

Результат:
    data/ner/mentions.parquet       по одной строке на упоминание сущности
    data/ner/entities.parquet       уникальные сущности + частота + гео-флаг
    data/ner/summary.json           статистика прогона
    data/ner/ner_cache.sqlite       кэш обработанных текстов

Примеры:
    python ner_extract.py
    python ner_extract.py --refresh
    python ner_extract.py --batch-size 1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from natasha import Doc, MorphVocab, NewsEmbedding, NewsNERTagger, Segmenter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "filtered" / "messages_for_ner.parquet"
DEFAULT_OUT = PROJECT_ROOT / "data" / "ner"
DEFAULT_CACHE = DEFAULT_OUT / "ner_cache.sqlite"

ALLOWED_TYPES = {"LOC", "ORG"}

# Организации, которые почти никогда не являются географической точкой.
# Их оставляем в mentions, но помечаем is_geo_candidate=False.
NON_GEO_ORGS = {
    "телеграм", "telegram", "телеграмм", "вконтакте", "вк", "vk",
    "ютуб", "youtube", "инстаграм", "instagram", "тикток", "tiktok",
    "ватсап", "whatsapp", "гугл", "google", "яндекс", "yandex",
    "википедия", "wikipedia", "apple", "сбербанк", "тинькофф",
    "альфа-банк", "мтс", "билайн", "мегафон", "теле2",
    "фсб", "мвд", "мчс", "роскомнадзор", "ркн", "оон", "ммм", "сми",
    "кпсс", "омон", "вмф", "фифа", "кинопоиск", "цб", "цк", "ер", "мк",
    "цик", "гибдд", "росгвардия", "фмс", "рпц", "верховный совет",
    "вооруженный сила", "православный церковь",
    "русский православный церковь",
}

# Разговорные сокращения, которые полезно свести к каноническому названию.
ENTITY_ALIASES = {
    "питер": "санкт-петербург",
    "спб": "санкт-петербург",
    "мск": "москва",
    "влг": "волгоград",
    "рф": "россия",
}

# Существительные, с которыми прилагательные должны стоять в женском роде.
FEM_NOUNS = {
    "область", "республика", "станица", "деревня", "улица", "площадь",
    "река", "гора", "столица",
}

# Мусор, который не сохраняем даже как упоминание.
STOP_ENTITIES = {
    "интернет", "сайт", "канал", "группа", "чат", "форум", "новости",
    "видео", "фото", "музыка", "фильм", "игра", "приложение", "телефон",
    "город", "городок", "район", "область", "край", "страна",
    "река", "озеро", "море", "улица", "проспект", "площадь",
    "ага", "ааа", "аа", "неа", "мда", "ээ", "эм", "ну", "оо", "ооо",
    "нг", "лс", "вс", "тв", "мк", "спс", "маш", "около", "дом", "бан",
    "тц", "земля", "не", "ор", "зп", "республика", "какой район",
}

MENTION_COLUMNS = [
    "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
    "text_hash", "entity_text", "entity_normal", "entity_type",
    "start", "end", "is_geo_candidate", "context",
]

MENTION_SCHEMA = pa.schema([
    ("chat_id", pa.string()),
    ("message_id", pa.int64()),
    ("user_id", pa.int64()),
    ("date_ts", pa.int64()),
    ("datetime_utc", pa.string()),
    ("text_hash", pa.string()),
    ("entity_text", pa.string()),
    ("entity_normal", pa.string()),
    ("entity_type", pa.string()),
    ("start", pa.int64()),
    ("end", pa.int64()),
    ("is_geo_candidate", pa.bool_()),
    ("context", pa.string()),
])

ENTITY_SCHEMA = pa.schema([
    ("entity_normal", pa.string()),
    ("entity_type", pa.string()),
    ("n_mentions", pa.int64()),
    ("n_messages", pa.int64()),
    ("n_users", pa.int64()),
    ("n_chats", pa.int64()),
    ("first_ts", pa.int64()),
    ("last_ts", pa.int64()),
    ("example_text", pa.string()),
    ("is_geo_candidate", pa.bool_()),
    ("needs_geocoding", pa.bool_()),
])

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS texts (
    text_hash     TEXT PRIMARY KEY,
    text_clean    TEXT NOT NULL,
    entities_json TEXT NOT NULL,
    n_entities    INTEGER NOT NULL,
    processed_at  TEXT NOT NULL
);
"""

_WS_RE = re.compile(r"\s+")
_HAS_LETTER_RE = re.compile(r"[а-яa-z]", re.IGNORECASE)
_URLISH_RE = re.compile(r"https?://|www\.|t\.me/|@|\.(?:ru|com|org|net|io|me|tv)\b")
_WORD_RE = re.compile(r"[А-Яа-яЁёA-Za-z]+(?:-[А-Яа-яЁёA-Za-z]+)*")
_BOT_RE = re.compile(r"(?:bot|бот|chat|чат|channel|канал)$", re.IGNORECASE)
_LATIN_SINGLE_RE = re.compile(r"^[a-z][a-z0-9_.-]+$")
_LATIN_WORDS_RE = re.compile(r"^[a-z0-9_.-]+(?:\s+[a-z0-9_.-]+)+$")


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def normalize_name(value: str) -> str:
    """Нижний регистр, ё→е, схлопывание пробелов и обрезка пунктуации."""
    value = (value or "").lower().replace("ё", "е")
    value = _WS_RE.sub(" ", value).strip()
    return value.strip(" .,;:!?\"'«»()[]{}—-–")


def build_extractor():
    """Загружает модели Natasha один раз и возвращает функцию extract(text)."""
    segmenter = Segmenter()
    morph_vocab = MorphVocab()
    embedding = NewsEmbedding()
    ner_tagger = NewsNERTagger(embedding)

    def extract(text: str) -> list[dict]:
        doc = Doc(text)
        doc.segment(segmenter)
        doc.tag_ner(ner_tagger)

        spans: list[dict] = []
        for span in doc.spans:
            if span.type not in ALLOWED_TYPES:
                continue
            try:
                span.normalize(morph_vocab)
            except Exception:  # noqa: BLE001 — нормализация не критична
                pass
            spans.append({
                "text": span.text,
                "normal": getattr(span, "normal", None) or span.text,
                "type": span.type,
                "start": int(span.start),
                "end": int(span.stop),
            })
        return spans

    return extract


def prepare_cache(conn: sqlite3.Connection, refresh: bool) -> None:
    if refresh:
        conn.execute("DROP TABLE IF EXISTS texts")
    conn.executescript(CACHE_SCHEMA)
    conn.commit()


def load_cached_hashes(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT text_hash FROM texts")}


def process_texts(
    conn: sqlite3.Connection,
    texts: pd.DataFrame,
    *,
    batch_size: int,
    errors: list[int],
) -> int:
    """Прогоняет отсутствующие в кэше тексты через Natasha."""
    if texts.empty:
        return 0

    extract = build_extractor()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    processed = 0
    started = time.perf_counter()

    for start in range(0, len(texts), batch_size):
        batch = texts.iloc[start:start + batch_size]
        rows = []
        for row in batch.itertuples(index=False):
            try:
                spans = extract(row.text_clean)
            except Exception as exc:  # noqa: BLE001
                errors[0] += 1
                spans = []
                print(
                    f"  NER error для {row.text_hash[:10]}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
            rows.append((
                row.text_hash,
                row.text_clean,
                json.dumps(spans, ensure_ascii=False),
                len(spans),
                now,
            ))
        conn.executemany(
            """
            INSERT OR REPLACE INTO texts
                (text_hash, text_clean, entities_json, n_entities, processed_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        processed += len(batch)
        elapsed = time.perf_counter() - started
        speed = processed / elapsed if elapsed else 0
        print(f"  NER: {processed}/{len(texts)} текстов, {speed:.0f} текстов/с",
              file=sys.stderr)

    return processed


def fetch_cached_entities(
    conn: sqlite3.Connection,
    hashes: list[str],
) -> dict[str, list[dict]]:
    """Достаёт сущности из кэша порциями (лимит параметров SQLite)."""
    result: dict[str, list[dict]] = {}
    for start in range(0, len(hashes), 500):
        part = hashes[start:start + 500]
        placeholders = ",".join("?" * len(part))
        query = (
            "SELECT text_hash, entities_json FROM texts "
            f"WHERE text_hash IN ({placeholders})"
        )
        for h, payload in conn.execute(query, part):
            result[h] = json.loads(payload)
    return result


def lemmatize_phrase(text: str, morph_vocab: MorphVocab) -> str:
    """Приводит каждое слово к начальной форме: «в Москве» → «москва»."""
    words = _WORD_RE.findall(text)
    if not words:
        return ""
    lemmas = []
    for word in words:
        lower = word.lower().replace("ё", "е")
        if re.fullmatch(r"[а-я-]+", lower):
            try:
                forms = morph_vocab.normal_forms(lower)
                lemmas.append(forms[0] if forms else lower)
            except Exception:  # noqa: BLE001
                lemmas.append(lower)
        else:
            lemmas.append(lower)
    return " ".join(lemmas)


def agree_feminine(phrase: str) -> str:
    """Согласует прилагательные с женским существительным в конце фразы."""
    parts = phrase.split()
    if len(parts) < 2 or parts[-1] not in FEM_NOUNS:
        return phrase
    for i in range(len(parts) - 1):
        word = parts[i]
        if word.endswith("ский"):
            parts[i] = word[:-4] + "ская"
        elif word.endswith("цкий"):
            parts[i] = word[:-4] + "цкая"
        elif word.endswith("ний"):
            parts[i] = word[:-3] + "няя"
        elif word.endswith("ий"):
            parts[i] = word[:-2] + "яя"
        elif word.endswith(("ый", "ой")):
            parts[i] = word[:-2] + "ая"
    return " ".join(parts)


def clean_entity(
    raw: dict,
    min_len: int,
    morph_vocab: MorphVocab,
) -> dict | None:
    entity_text = _WS_RE.sub(" ", (raw.get("text") or "")).strip()
    entity_type = raw.get("type")
    normal = normalize_name(lemmatize_phrase(entity_text, morph_vocab))
    if not normal:
        normal = normalize_name(raw.get("normal") or entity_text)
    normal = ENTITY_ALIASES.get(normal, normal)
    normal = agree_feminine(normal)

    if entity_type not in ALLOWED_TYPES:
        return None
    if len(normal) < min_len or not _HAS_LETTER_RE.search(normal):
        return None
    if normal in STOP_ENTITIES:
        return None
    if _URLISH_RE.search(normal) or "_" in normal:
        return None
    # Явные боты/чаты/каналы в названии — не география.
    if entity_type == "ORG" and _BOT_RE.search(normal):
        return None

    if not entity_text:
        entity_text = normal

    if entity_type == "LOC":
        is_geo = True
    else:
        words = normal.split()
        is_geo = (
            normal not in NON_GEO_ORGS
            and not any(w in NON_GEO_ORGS for w in words)
            and not _LATIN_SINGLE_RE.fullmatch(normal)
            and not _LATIN_WORDS_RE.fullmatch(normal)
            and "." not in normal
        )
    return {
        "entity_text": entity_text,
        "entity_normal": normal,
        "entity_type": entity_type,
        "start": int(raw.get("start", -1)),
        "end": int(raw.get("end", -1)),
        "is_geo_candidate": is_geo,
    }


def iter_input_batches(path: Path, batch_size: int):
    pf = pq.ParquetFile(path)
    columns = [
        "chat_id", "message_id", "user_id", "date_ts", "datetime_utc",
        "text_clean",
    ]
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pandas()


def export_mentions(
    conn: sqlite3.Connection,
    input_path: Path,
    out_path: Path,
    *,
    batch_size: int,
    min_entity_len: int,
    stats: dict,
) -> int:
    """Стримит mentions.parquet и параллельно копит статистику сущностей."""
    tmp = out_path.with_name(out_path.name + ".tmp")
    writer: pq.ParquetWriter | None = None
    morph_vocab = MorphVocab()
    n_mentions = 0

    try:
        for chunk in iter_input_batches(input_path, batch_size):
            chunk = chunk.copy()
            chunk["text_hash"] = chunk["text_clean"].map(text_hash)
            cached = fetch_cached_entities(conn, chunk["text_hash"].unique().tolist())

            rows: list[dict] = []
            for msg in chunk.itertuples(index=False):
                entities = cached.get(msg.text_hash, [])
                for raw in entities:
                    entity = clean_entity(raw, min_entity_len, morph_vocab)
                    if entity is None:
                        continue
                    rows.append({
                        "chat_id": msg.chat_id,
                        "message_id": msg.message_id,
                        "user_id": msg.user_id,
                        "date_ts": msg.date_ts,
                        "datetime_utc": msg.datetime_utc,
                        "text_hash": msg.text_hash,
                        **entity,
                        "context": msg.text_clean[:300],
                    })

            if rows:
                df = pd.DataFrame(rows, columns=MENTION_COLUMNS)
                table = pa.Table.from_pandas(
                    df, schema=MENTION_SCHEMA, preserve_index=False
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        str(tmp), MENTION_SCHEMA, compression="zstd"
                    )
                writer.write_table(table)
                n_mentions += len(df)
                update_entity_stats(df, stats)

        if writer is not None:
            writer.close()
            writer = None
        else:
            empty = pa.Table.from_pylist([], schema=MENTION_SCHEMA)
            pq.write_table(empty, str(tmp), compression="zstd")
        tmp.replace(out_path)
    finally:
        if writer is not None:
            writer.close()
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    return n_mentions


def update_entity_stats(df: pd.DataFrame, stats: dict) -> None:
    """Обновляет агрегаты по сущностям без хранения всех упоминаний в памяти."""
    for (normal, entity_type), group in df.groupby(
        ["entity_normal", "entity_type"], sort=False
    ):
        key = (normal, entity_type)
        item = stats.setdefault(key, {
            "n_mentions": 0,
            "n_messages": 0,
            "users": set(),
            "chats": set(),
            "first_ts": None,
            "last_ts": None,
            "example_text": None,
            "is_geo_candidate": bool(group["is_geo_candidate"].iloc[0]),
        })
        item["n_mentions"] += len(group)
        item["users"].update(int(x) for x in group["user_id"])
        item["chats"].update(str(x) for x in group["chat_id"])
        first = int(group["date_ts"].min())
        last = int(group["date_ts"].max())
        item["first_ts"] = first if item["first_ts"] is None else min(item["first_ts"], first)
        item["last_ts"] = last if item["last_ts"] is None else max(item["last_ts"], last)
        if item["example_text"] is None:
            item["example_text"] = str(group["context"].iloc[0])

    # n_messages считаем по уникальным сообщениям, а не по упоминаниям.
    unique = df.drop_duplicates(
        subset=["chat_id", "message_id", "entity_normal", "entity_type"]
    )
    for (normal, entity_type), group in unique.groupby(
        ["entity_normal", "entity_type"], sort=False
    ):
        stats[(normal, entity_type)]["n_messages"] += len(group)


def write_entities(stats: dict, path: Path) -> int:
    rows = []
    for (normal, entity_type), item in stats.items():
        candidate = bool(item["is_geo_candidate"])
        rows.append({
            "entity_normal": normal,
            "entity_type": entity_type,
            "n_mentions": item["n_mentions"],
            "n_messages": item["n_messages"],
            "n_users": len(item["users"]),
            "n_chats": len(item["chats"]),
            "first_ts": item["first_ts"],
            "last_ts": item["last_ts"],
            "example_text": item["example_text"],
            "is_geo_candidate": candidate,
            "needs_geocoding": candidate,
        })

    rows.sort(key=lambda r: (r["n_mentions"], r["n_messages"]), reverse=True)
    df = pd.DataFrame(rows, columns=[f.name for f in ENTITY_SCHEMA])
    tmp = path.with_name(path.name + ".tmp")
    if df.empty:
        table = pa.Table.from_pylist([], schema=ENTITY_SCHEMA)
    else:
        table = pa.Table.from_pandas(df, schema=ENTITY_SCHEMA, preserve_index=False)
    pq.write_table(table, str(tmp), compression="zstd")
    tmp.replace(path)
    return len(df)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--min-entity-len", type=int, default=2)
    parser.add_argument("--refresh", action="store_true",
                        help="заново прогнать все тексты, игнорируя кэш")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Нет входного файла: {args.input}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    conn = sqlite3.connect(args.cache)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    prepare_cache(conn, args.refresh)

    events: list[int] = [0]
    try:
        print("Читаю уникальные тексты...", file=sys.stderr)
        messages = pd.read_parquet(args.input, columns=["text_clean"])
        unique = messages.drop_duplicates("text_clean").copy()
        unique["text_hash"] = unique["text_clean"].map(text_hash)

        cached = load_cached_hashes(conn)
        todo = unique.loc[
            ~unique["text_hash"].isin(cached), ["text_hash", "text_clean"]
        ].reset_index(drop=True)

        print(
            f"Текстов всего: {len(unique)}, в кэше: {len(cached)}, "
            f"к обработке: {len(todo)}",
            file=sys.stderr,
        )
        processed_now = process_texts(
            conn, todo, batch_size=args.batch_size, errors=events
        )

        stats: dict = {}
        print("Экспорт упоминаний...", file=sys.stderr)
        n_mentions = export_mentions(
            conn,
            args.input,
            args.out_dir / "mentions.parquet",
            batch_size=args.batch_size,
            min_entity_len=args.min_entity_len,
            stats=stats,
        )
        n_entities = write_entities(stats, args.out_dir / "entities.parquet")

        top = sorted(
            stats.items(), key=lambda kv: kv[1]["n_mentions"], reverse=True
        )[:20]
        summary = {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "input": str(args.input),
            "cache": str(args.cache),
            "elapsed_sec": round(time.perf_counter() - started, 2),
            "counts": {
                "messages": int(pq.ParquetFile(args.input).metadata.num_rows),
                "unique_texts": int(len(unique)),
                "cached_before": int(len(cached)),
                "processed_now": int(processed_now),
                "ner_errors": events[0] if events else 0,
                "mentions": n_mentions,
                "entities": n_entities,
                "geo_candidates": int(sum(
                    1 for item in stats.values() if item["is_geo_candidate"]
                )),
            },
            "top_entities": [
                {
                    "normal": key[0],
                    "type": key[1],
                    "mentions": item["n_mentions"],
                    "messages": item["n_messages"],
                    "users": len(item["users"]),
                }
                for key, item in top
            ],
        }
        (args.out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        c = summary["counts"]
        print(
            "NER завершён:\n"
            f"  уникальных текстов: {c['unique_texts']}, "
            f"обработано сейчас: {c['processed_now']}\n"
            f"  упоминаний: {c['mentions']}, уникальных сущностей: {c['entities']} "
            f"(гео-кандидатов: {c['geo_candidates']})\n"
            f"  результат: {args.out_dir}"
        )
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
