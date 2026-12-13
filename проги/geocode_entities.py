"""Геокодирование сущностей через публичный Nominatim.

ВАЖНО: политика Nominatim (https://operations.osmfoundation.org/policies/nominatim/)
разрешает не более 1 запроса в секунду, один поток, с обязательным кэшированием.
Скрипт жёстко ограничивает скорость 1 rps и кэширует все ответы в SQLite.
Данные © OpenStreetMap contributors, ODbL 1.0.

Что делает:
  1. читает entities.parquet и mentions.parquet после NER;
  2. определяет город-якорь для каждого чата и пользователя;
  3. отбрасывает страны/континенты, редкие сущности и локальные объекты
     без якоря;
  4. геокодирует уникальные задачи (сущность + город-якорь);
  5. сохраняет координаты, статус и присоединяет их к упоминаниям.

Результат:
    data/geo/geocodes.parquet       уникальные задачи + координаты
    data/geo/mentions_geo.parquet   упоминания с координатами
    data/geo/anchors.parquet        города-якоря чатов и пользователей
    data/geo/summary.json           статистика прогона
    data/geo/geocode_cache.sqlite   кэш запросов

Примеры:
    python geocode_entities.py --dry-run
    python geocode_entities.py --contact you@example.com
    python geocode_entities.py --min-mentions 3 --max-tasks 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENTITIES = PROJECT_ROOT / "data" / "ner" / "entities.parquet"
DEFAULT_MENTIONS = PROJECT_ROOT / "data" / "ner" / "mentions.parquet"
DEFAULT_OUT = PROJECT_ROOT / "data" / "geo"
DEFAULT_CACHE = DEFAULT_OUT / "geocode_cache.sqlite"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
MAX_RPS = 1.0
ATTRIBUTION = "Geocoding data © OpenStreetMap contributors, ODbL 1.0"

COUNTRY_NAMES = {
    "россия", "рф", "сша", "ссср", "украина", "германия", "европа", "китай",
    "франция", "казахстан", "англия", "армения", "америка", "беларусь",
    "молдова", "грузия", "польша", "италия", "испания", "турция", "египет",
    "таиланд", "израиль", "латвия", "литва", "эстония", "финляндия",
    "швеция", "норвегия", "дания", "нидерланды", "бельгия", "швейцария",
    "австрия", "чехия", "словакия", "венгрия", "румыния", "болгария",
    "сербия", "хорватия", "греция", "португалия", "мексика", "бразилия",
    "аргентина", "канада", "австралия", "япония", "корея", "индия",
    "вьетнам", "индонезия", "оаэ", "кипр", "мальта", "исландия",
    "ирландия", "люксембург", "словения", "босния", "албания", "македония",
    "черногория", "азия", "африка", "антарктида", "восток", "запад",
    "великобритания", "узбекистан", "азербайджан", "кыргызстан",
    "таджикистан", "туркменистан", "молдавия", "абхазия", "южная осетия",
    "приднестровье", "рсфср", "иран", "куба", "сирия", "ирак", "ливия",
    "алжир", "марокко", "тунис", "судан", "эфиопия", "кения", "нигерия",
    "юар", "саудовская аравия", "катар", "кувейт", "пакистан",
    "бангладеш", "шри-ланка", "непал", "монголия", "северная корея",
    "южная корея", "тайвань", "филиппины", "малайзия", "сингапур",
    "новая зеландия", "чили", "перу", "колумбия", "венесуэла", "уругвай",
    "парагвай", "боливия", "эквадор", "панама", "коста-рика", "гватемала",
    "гондурас", "никарагуа", "сальвадор", "доминикана", "гаити", "ямайка",
    "russia", "usa", "germany", "france", "china", "ukraine", "belarus",
    "kazakhstan", "armenia", "georgia", "poland", "italy", "spain", "turkey",
    "egypt", "thailand", "israel", "latvia", "lithuania", "estonia",
    "finland", "sweden", "norway", "denmark", "netherlands", "belgium",
    "switzerland", "austria", "czechia", "slovakia", "hungary", "romania",
    "bulgaria", "serbia", "croatia", "greece", "portugal", "mexico",
    "brazil", "argentina", "canada", "australia", "japan", "korea", "india",
}

REGION_WORDS = {"область", "край", "республика", "автономный", "автономная", "крым"}
LOCAL_SUFFIXES = {
    "район", "улица", "проспект", "площадь", "переулок", "бульвар", "шоссе",
    "микрорайон", "квартал", "деревня", "поселок", "село", "станица",
    "хутор", "тц", "трц", "магазин", "кинотеатр", "парк", "клуб", "кафе",
    "ресторан", "школа", "университет", "институт", "вокзал", "аэропорт",
    "больница", "поликлиника", "завод", "фабрика", "стадион", "дворец",
    "центр", "бассейн", "музей", "театр", "библиотека", "гостиница",
    "отель", "рынок", "ярмарка",
}

DEFAULT_LOCAL_COUNTRYCODES = "ru,by,kz,ua,am,ge,md,az,lv,lt,ee"

CITY_TYPES = {
    "city", "town", "village", "hamlet", "municipality", "administrative",
    "state", "region", "province", "county", "suburb", "quarter",
    "neighbourhood", "borough", "district", "locality",
}

# Слова, которые NER иногда принимает за LOC, но геокодировать их бессмысленно.
GEO_STOPWORDS = {
    "сегодня", "вчера", "завтра", "сейчас", "здесь", "там", "тут",
    "мир", "земля", "война", "дом", "город", "страна", "область",
    "район", "улица", "река", "море", "лес", "поле", "село", "деревня",
    "поселок", "центр", "юг", "север", "восток", "запад", "лев", "волга",
    "русь", "пфо", "цфо", "сзфо", "уфо", "сфо", "дфо", "юфо", "скфо",
    "луна", "марс", "солнце", "венера", "хм", "парк", "тц", "трц",
    "ми мо", "сарик",
}

# Сетевые заведения и типовые названия районов: даже если NER пометил их
# как LOC, без города-якоря они бессмысленны.
FORCE_LOCAL = {
    "ашан", "окей", "лента", "магнит", "пятерочка", "дикси", "перекресток",
    "вкусвилл", "кремль", "московский кремль", "красная площадь", "мгу",
    "кировский", "московский", "ворошиловский", "красноармейский",
    "ленинский", "октябрьский", "советский", "центральный", "северный",
    "южный", "западный", "восточный", "приморский", "заводской",
}

CANONICAL_ALIASES = {
    "питер": "санкт-петербург",
    "спб": "санкт-петербург",
    "петербург": "санкт-петербург",
    "мск": "москва",
    "влг": "волгоград",
    "самар": "самара",
    "рф": "россия",
}
CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS nominatim_cache (
    query_hash   TEXT PRIMARY KEY,
    query        TEXT NOT NULL,
    countrycodes TEXT NOT NULL,
    raw_json     TEXT,
    error        TEXT,
    fetched_at   TEXT NOT NULL
);
"""

GEOCODE_COLUMNS = [
    "task_key", "query", "entity_normal", "entity_type", "scope", "anchor",
    "n_mentions", "n_users", "n_chats", "example_text", "status",
    "lat", "lon", "display_name", "osm_type", "osm_id", "class", "type",
    "addresstype", "importance", "country_code", "address_json", "error",
]

_WS_RE = re.compile(r"\s+")


def sha1(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def normalize_text(value: str) -> str:
    text = _WS_RE.sub(" ", (value or "").lower().replace("ё", "е")).strip()
    return CANONICAL_ALIASES.get(text, text)


def is_country(normal: str) -> bool:
    return normal in COUNTRY_NAMES or normal.endswith("федерация")


def is_region(normal: str) -> bool:
    return any(word in REGION_WORDS for word in normal.split())


def is_local(normal: str) -> bool:
    return bool(normal.split()) and normal.split()[-1] in LOCAL_SUFFIXES


def classify_scope(normal: str, entity_type: str, city_names: set[str]) -> str:
    if normal in FORCE_LOCAL:
        return "local"
    if is_country(normal):
        return "country"
    if entity_type == "ORG" and normal in city_names:
        return "city"
    if entity_type == "LOC":
        if is_region(normal):
            return "region"
        if is_local(normal):
            return "local"
        return "city"
    return "local"


@dataclass
class Anchor:
    name: str
    n_mentions: int
    share: float


def top_anchors(
    loc_mentions: pd.DataFrame,
    key: str,
    min_mentions: int,
    min_share: float,
) -> dict:
    if loc_mentions.empty:
        return {}
    counts = (
        loc_mentions.groupby([key, "entity_normal"])
        .size()
        .rename("n")
        .reset_index()
    )
    totals = loc_mentions.groupby(key).size().rename("total").reset_index()
    counts = counts.merge(totals, on=key)
    counts["share"] = counts["n"] / counts["total"]
    counts = (
        counts.sort_values([key, "n"], ascending=[True, False])
        .drop_duplicates(key)
    )
    counts = counts[(counts["n"] >= min_mentions) & (counts["share"] >= min_share)]
    return {
        row[key]: Anchor(str(row["entity_normal"]), int(row["n"]), float(row["share"]))
        for _, row in counts.iterrows()
    }


def build_anchors(
    mentions: pd.DataFrame,
    min_mentions: int,
    min_share: float,
) -> tuple[dict, dict, pd.DataFrame]:
    loc = mentions[
        (mentions["entity_type"] == "LOC")
        & (mentions["is_geo_candidate"])
    ].copy()
    loc["entity_normal"] = loc["entity_normal"].map(normalize_text)
    loc = loc[
        ~loc["entity_normal"].map(is_country)
        & ~loc["entity_normal"].map(is_region)
        & ~loc["entity_normal"].map(is_local)
    ]
    chat_anchors = top_anchors(loc, "chat_id", min_mentions, min_share)
    user_anchors = top_anchors(loc, "user_id", min_mentions, min_share)
    return chat_anchors, user_anchors, loc


def build_tasks(
    mentions: pd.DataFrame,
    entities: pd.DataFrame,
    chat_anchors: dict,
    user_anchors: dict,
    city_names: set[str],
    min_mentions: int,
    local_countrycodes: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    entity_counts = {
        (normalize_text(str(row.entity_normal)), str(row.entity_type)): int(row.n_mentions)
        for row in entities.itertuples(index=False)
    }

    tasks: dict[str, dict] = {}
    mentions = mentions.copy()
    mentions["task_key"] = None
    stats = {
        "skipped_country": 0,
        "skipped_min_mentions": 0,
        "skipped_no_anchor": 0,
        "skipped_stopword": 0,
        "unknown_scope": 0,
    }

    for idx, row in mentions.iterrows():
        if not bool(row["is_geo_candidate"]):
            continue
        normal = normalize_text(str(row["entity_normal"]))
        entity_type = str(row["entity_type"])
        scope = classify_scope(normal, entity_type, city_names)

        if scope == "country":
            stats["skipped_country"] += 1
            continue
        if normal in GEO_STOPWORDS:
            stats["skipped_stopword"] += 1
            continue
        if entity_counts.get((normal, entity_type), 0) < min_mentions:
            stats["skipped_min_mentions"] += 1
            continue

        anchor = None
        if scope == "local":
            anchor = chat_anchors.get(str(row["chat_id"])) or user_anchors.get(int(row["user_id"]))
            if anchor is None:
                stats["skipped_no_anchor"] += 1
                continue

        if scope == "local":
            query = f"{normal}, {anchor.name}"
            countrycodes = local_countrycodes
        elif scope == "region":
            query = normal
            countrycodes = local_countrycodes
        else:
            query = normal
            countrycodes = ""

        key = sha1(f"{query}|{scope}|{countrycodes}")
        mentions.at[idx, "task_key"] = key
        item = tasks.setdefault(key, {
            "task_key": key,
            "query": query,
            "entity_normal": normal,
            "entity_type": entity_type,
            "scope": scope,
            "anchor": anchor.name if anchor else "",
            "countrycodes": countrycodes,
            "n_mentions": 0,
            "users": set(),
            "chats": set(),
            "example_text": str(row.get("context", ""))[:200],
            "types": set(),
        })
        item["n_mentions"] += 1
        item["users"].add(int(row["user_id"]))
        item["chats"].add(str(row["chat_id"]))
        item["types"].add(entity_type)

    rows = []
    for item in tasks.values():
        types = item.pop("types")
        rows.append({
            "task_key": item["task_key"],
            "query": item["query"],
            "entity_normal": item["entity_normal"],
            "entity_type": "LOC" if "LOC" in types else next(iter(types)),
            "scope": item["scope"],
            "anchor": item["anchor"],
            "countrycodes": item["countrycodes"],
            "n_mentions": item["n_mentions"],
            "n_users": len(item["users"]),
            "n_chats": len(item["chats"]),
            "example_text": item["example_text"],
        })
    task_df = pd.DataFrame(rows, columns=[
        "task_key", "query", "entity_normal", "entity_type", "scope",
        "anchor", "countrycodes", "n_mentions", "n_users", "n_chats",
        "example_text",
    ]).sort_values("n_mentions", ascending=False).reset_index(drop=True)
    return task_df, mentions, stats


class NominatimClient:
    def __init__(
        self,
        *,
        user_agent: str,
        contact: str,
        rps: float,
        timeout: float,
        retries: int,
    ):
        self.user_agent = user_agent
        self.contact = contact
        self.rps = min(rps, MAX_RPS)
        self.min_interval = 1.0 / self.rps
        self.timeout = timeout
        self.retries = retries
        self._next_at = 0.0

    def _wait(self) -> None:
        delay = self._next_at - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next_at = time.monotonic() + self.min_interval

    def search(
        self,
        query: str,
        countrycodes: str,
        limit: int,
    ) -> tuple[list[dict] | None, str | None]:
        params = {
            "q": query,
            "format": "jsonv2",
            "limit": str(limit),
            "addressdetails": "1",
            "accept-language": "ru",
            "dedupe": "1",
        }
        if countrycodes:
            params["countrycodes"] = countrycodes
        if self.contact and "@" in self.contact:
            params["email"] = self.contact
        url = f"{NOMINATIM_URL}?{urlencode(params)}"

        for attempt in range(self.retries + 1):
            self._wait()
            try:
                request = Request(url, headers={
                    "User-Agent": self.user_agent,
                    "Accept": "application/json",
                })
                with urlopen(request, timeout=self.timeout) as response:
                    payload = response.read().decode("utf-8")
                return json.loads(payload), None
            except HTTPError as exc:
                if exc.code in (429, 503) and attempt < self.retries:
                    retry_after = exc.headers.get("Retry-After")
                    try:
                        wait = float(retry_after) if retry_after else 2 ** attempt
                    except ValueError:
                        wait = 2 ** attempt
                    time.sleep(max(wait, self.min_interval))
                    continue
                return None, f"HTTP {exc.code}"
            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                if attempt < self.retries:
                    time.sleep(max(2 ** attempt, self.min_interval))
                    continue
                return None, f"{type(exc).__name__}: {exc}"
        return None, "retries exhausted"


def anchor_matches(result: dict, anchor: str) -> bool:
    haystack = " ".join(
        [str(result.get("display_name", ""))]
        + [str(v) for v in (result.get("address") or {}).values()]
    ).lower()
    tokens = [t for t in normalize_text(anchor).split() if t]
    return bool(tokens) and all(t in haystack for t in tokens)


def validate_result(
    results: list[dict] | None,
    task: pd.Series,
    *,
    min_importance: float,
    error: str | None,
) -> dict:
    out = {
        "status": "error" if error else "not_found",
        "lat": None,
        "lon": None,
        "display_name": "",
        "osm_type": "",
        "osm_id": None,
        "class": "",
        "type": "",
        "addresstype": "",
        "importance": None,
        "country_code": "",
        "address_json": "",
        "error": error or "",
    }
    if results is None:
        return out
    if not results:
        return out

    chosen = None
    status = "ok"
    if task["scope"] == "local":
        for candidate in results:
            if anchor_matches(candidate, str(task["anchor"])):
                chosen = candidate
                break
        if chosen is None:
            chosen = results[0]
            status = "wrong_region"
    else:
        chosen = results[0]

    address = chosen.get("address") or {}
    addresstype = str(chosen.get("addresstype") or chosen.get("type") or "")
    importance = chosen.get("importance")
    importance = float(importance) if importance is not None else None

    if status == "ok":
        if addresstype in {"country", "continent"}:
            status = "too_broad"
        elif task["scope"] == "city" and addresstype and addresstype not in CITY_TYPES:
            status = "wrong_type"
        elif task["scope"] == "city" and importance is not None and importance < min_importance:
            status = "low_confidence"

    out.update({
        "status": status,
        "lat": float(chosen["lat"]) if chosen.get("lat") is not None else None,
        "lon": float(chosen["lon"]) if chosen.get("lon") is not None else None,
        "display_name": str(chosen.get("display_name", "")),
        "osm_type": str(chosen.get("osm_type", "")),
        "osm_id": chosen.get("osm_id"),
        "class": str(chosen.get("class", "")),
        "type": str(chosen.get("type", "")),
        "addresstype": addresstype,
        "importance": importance,
        "country_code": str(address.get("country_code", "")),
        "address_json": json.dumps(address, ensure_ascii=False),
    })
    return out


def cache_init(conn: sqlite3.Connection) -> None:
    conn.executescript(CACHE_SCHEMA)
    conn.commit()


def cache_get(conn: sqlite3.Connection, key: str):
    return conn.execute(
        "SELECT raw_json, error FROM nominatim_cache WHERE query_hash = ?",
        (key,),
    ).fetchone()


def cache_put(
    conn: sqlite3.Connection,
    key: str,
    query: str,
    countrycodes: str,
    raw_json: str | None,
    error: str | None,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO nominatim_cache
            (query_hash, query, countrycodes, raw_json, error, fetched_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            key, query, countrycodes, raw_json, error,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.commit()


def write_parquet(df: pd.DataFrame, path: Path, schema: pa.Schema | None = None) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if schema is not None:
        table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    else:
        table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, str(tmp), compression="zstd")
    tmp.replace(path)
    return len(df)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entities", type=Path, default=DEFAULT_ENTITIES)
    parser.add_argument("--mentions", type=Path, default=DEFAULT_MENTIONS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--min-mentions", type=int, default=2,
                        help="минимум упоминаний сущности во всём датасете")
    parser.add_argument("--anchor-min-mentions", type=int, default=3,
                        help="минимум упоминаний города для якоря чата/пользователя")
    parser.add_argument("--anchor-min-share", type=float, default=0.1,
                        help="минимальная доля города среди LOC-упоминаний")
    parser.add_argument("--local-countrycodes", default=DEFAULT_LOCAL_COUNTRYCODES,
                        help="страны для локальных запросов и регионов")
    parser.add_argument("--min-importance", type=float, default=0.5,
                        help="порог importance для городов без якоря")
    parser.add_argument("--rps", type=float, default=MAX_RPS,
                        help="запросов в секунду; политика Nominatim: максимум 1")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--contact", default="",
                        help="email или URL для User-Agent (желательно указать)")
    parser.add_argument("--user-agent", default="",
                        help="полный User-Agent, переопределяет автоматический")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="игнорировать старый кэш и запросить заново")
    parser.add_argument("--retry-failed", action="store_true",
                        help="повторить запросы, завершившиеся ошибкой")
    parser.add_argument("--max-tasks", type=int, default=None,
                        help="ограничить число запросов (для проверки)")
    parser.add_argument("--dry-run", action="store_true",
                        help="только построить задачи и показать статистику")
    args = parser.parse_args()

    if args.rps > MAX_RPS:
        print(
            f"Nominatim разрешает максимум {MAX_RPS:.0f} запрос/с. "
            f"Значение {args.rps:g} снижено до {MAX_RPS:.0f}.",
            file=sys.stderr,
        )
        args.rps = MAX_RPS
    if args.rps <= 0:
        print("--rps должен быть больше нуля", file=sys.stderr)
        return 1
    if not args.contact:
        print(
            "Предупреждение: укажите --contact (email/URL) для вежливого User-Agent.",
            file=sys.stderr,
        )

    if not args.entities.exists() or not args.mentions.exists():
        print("Нет entities.parquet или mentions.parquet после NER", file=sys.stderr)
        return 1

    entities = pd.read_parquet(args.entities)
    mentions = pd.read_parquet(args.mentions)
    mentions["entity_normal"] = mentions["entity_normal"].map(normalize_text)

    chat_anchors, user_anchors, loc_mentions = build_anchors(
        mentions, args.anchor_min_mentions, args.anchor_min_share
    )
    city_names = {
        normalize_text(str(x))
        for x in entities.loc[
            (entities["entity_type"] == "LOC")
            & (entities["is_geo_candidate"]),
            "entity_normal",
        ]
        if not is_country(normalize_text(str(x)))
        and not is_region(normalize_text(str(x)))
        and not is_local(normalize_text(str(x)))
    }

    tasks, mentions, skipped = build_tasks(
        mentions, entities, chat_anchors, user_anchors, city_names,
        args.min_mentions, args.local_countrycodes,
    )
    if args.max_tasks:
        tasks = tasks.head(args.max_tasks).copy()

    scope_counts = tasks["scope"].value_counts().to_dict() if len(tasks) else {}
    print(
        f"Городов-якорей: чатов={len(chat_anchors)}, пользователей={len(user_anchors)}; "
        f"задач геокодирования={len(tasks)}; "
        f"пропущено: страны={skipped['skipped_country']}, "
        f"редкие={skipped['skipped_min_mentions']}, "
        f"без якоря={skipped['skipped_no_anchor']}, "
        f"стоп-слова={skipped['skipped_stopword']}"
    )
    print(f"Типы задач: {scope_counts}")
    if args.dry_run:
        print("Dry-run: запросы к Nominatim не выполнялись.")
        if len(tasks):
            print("\nТоп задач:")
            print(
                tasks.head(20)[[
                    "query", "scope", "anchor", "n_mentions", "n_users"
                ]].to_string(index=False)
            )
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(args.cache)
    conn.execute("PRAGMA journal_mode=WAL")
    cache_init(conn)

    user_agent = args.user_agent or (
        "coursework-geocoder/1.0 (educational project; contact: "
        f"{args.contact or 'not specified'})"
    )
    client = NominatimClient(
        user_agent=user_agent,
        contact=args.contact,
        rps=args.rps,
        timeout=args.timeout,
        retries=args.retries,
    )

    rows = []
    cache_hits = requests_made = 0
    statuses: dict[str, int] = {}
    started = time.perf_counter()

    try:
        for i, task in enumerate(tasks.itertuples(index=False), 1):
            cached = None if args.refresh_cache else cache_get(conn, task.task_key)
            error = None
            results = None
            if cached is not None:
                raw_json, cached_error = cached
                if not (args.retry_failed and cached_error):
                    cache_hits += 1
                    if raw_json:
                        try:
                            results = json.loads(raw_json)
                        except json.JSONDecodeError:
                            error = "bad cache json"
                    else:
                        error = cached_error
            if results is None and error is None:
                limit = 5 if task.scope == "local" else 1
                results, error = client.search(task.query, task.countrycodes, limit)
                requests_made += 1
                cache_put(
                    conn, task.task_key, task.query, task.countrycodes,
                    json.dumps(results, ensure_ascii=False) if results is not None else None,
                    error,
                )

            result = validate_result(
                results, pd.Series(task._asdict()),
                min_importance=args.min_importance, error=error,
            )
            statuses[result["status"]] = statuses.get(result["status"], 0) + 1
            rows.append({
                "task_key": task.task_key,
                "query": task.query,
                "entity_normal": task.entity_normal,
                "entity_type": task.entity_type,
                "scope": task.scope,
                "anchor": task.anchor,
                "n_mentions": task.n_mentions,
                "n_users": task.n_users,
                "n_chats": task.n_chats,
                "example_text": task.example_text,
                **result,
            })
            if i % 25 == 0 or i == len(tasks):
                elapsed = time.perf_counter() - started
                print(
                    f"  {i}/{len(tasks)}; запросов={requests_made}, "
                    f"кэш={cache_hits}, {elapsed:.0f} c",
                    file=sys.stderr,
                )
    finally:
        conn.close()

    geocodes = pd.DataFrame(rows, columns=GEOCODE_COLUMNS)
    geocodes.to_parquet(args.out_dir / "geocodes.parquet", index=False, compression="zstd")

    geo_join = geocodes[[
        "task_key", "lat", "lon", "status", "display_name",
        "country_code", "importance",
    ]]
    mentions_geo = mentions.merge(geo_join, on="task_key", how="left")
    mentions_geo.to_parquet(
        args.out_dir / "mentions_geo.parquet", index=False, compression="zstd"
    )

    anchor_rows = []
    for level, mapping in (("chat", chat_anchors), ("user", user_anchors)):
        for key, anchor in mapping.items():
            anchor_rows.append({
                "level": level, "id": str(key), "anchor": anchor.name,
                "n_mentions": anchor.n_mentions, "share": anchor.share,
            })
    pd.DataFrame(
        anchor_rows,
        columns=["level", "id", "anchor", "n_mentions", "share"],
    ).to_parquet(
        args.out_dir / "anchors.parquet", index=False, compression="zstd"
    )

    ok = geocodes[geocodes["status"] == "ok"]
    top = [
        {
            "entity_normal": str(row.entity_normal),
            "anchor": str(row.anchor),
            "n_mentions": int(row.n_mentions),
            "display_name": str(row.display_name),
        }
        for row in ok.sort_values("n_mentions", ascending=False).head(20).itertuples()
    ]
    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attribution": ATTRIBUTION,
        "policy": {
            "max_requests_per_second": MAX_RPS,
            "effective_rps": args.rps,
            "single_thread": True,
            "cached": True,
        },
        "params": {
            "min_mentions": args.min_mentions,
            "anchor_min_mentions": args.anchor_min_mentions,
            "anchor_min_share": args.anchor_min_share,
            "min_importance": args.min_importance,
            "local_countrycodes": args.local_countrycodes,
        },
        "counts": {
            "entities": int(len(entities)),
            "mentions": int(len(mentions)),
            "chat_anchors": len(chat_anchors),
            "user_anchors": len(user_anchors),
            "tasks": int(len(geocodes)),
            "cache_hits": cache_hits,
            "requests": requests_made,
            "ok": int((geocodes["status"] == "ok").sum()),
            "not_found": int((geocodes["status"] == "not_found").sum()),
            "low_confidence": int((geocodes["status"] == "low_confidence").sum()),
            "wrong_region": int((geocodes["status"] == "wrong_region").sum()),
            "wrong_type": int((geocodes["status"] == "wrong_type").sum()),
            "too_broad": int((geocodes["status"] == "too_broad").sum()),
            "errors": int((geocodes["status"] == "error").sum()),
            "skipped": skipped,
            "statuses": statuses,
        },
        "top_geocoded": top,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"\nГотово: задач={len(geocodes)}, ok={summary['counts']['ok']}, "
        f"not_found={summary['counts']['not_found']}, "
        f"low_confidence={summary['counts']['low_confidence']}, "
        f"wrong_region={summary['counts']['wrong_region']}, "
        f"wrong_type={summary['counts']['wrong_type']}, "
        f"errors={summary['counts']['errors']}"
    )
    print(f"Результат: {args.out_dir}")
    print(ATTRIBUTION)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
