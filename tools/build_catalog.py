"""Собирает films.json из Wikidata, описаний и казахстанского мини-датасета.

    uv run python tools/build_catalog.py

Откуда что берётся:
- год, длительность, страны, языки и жанры — из Wikidata (SPARQL), фильм ищется
  по IMDb id (P345) или по Q-номеру; сырые значения сохраняются в
  data/wikidata_snapshot.json, чтобы каждую цифру можно было сверить;
- описание — короткий пересказ сюжета по-русски из data/films_seed.json
  (одно предложение: весь каталог должен поместиться в контекст 4096 токенов);
- пять казахстанских фильмов из раздатки (data/films_kz_example.json) берутся
  как есть, со своими источниками; заменяется только описание, на более
  короткое.

Правила приведения к формату каталога (всё в коде ниже):
- year: самая ранняя дата публикации (P577);
- minutes: длительность (P2047) в минутах; если значений несколько, берётся
  наибольшее (полная версия, а не сокращённая);
- countries, languages: русские названия из Wikidata, «язык» отбрасывается,
  «Республика Корея» → «Южная Корея»;
- genres: жанры Wikidata (P136) по таблице GENRES, плюс «мультфильм», если
  фильм в Wikidata записан как анимационный (P31); не больше трёх, порядок
  важности в GENRE_ORDER.
"""

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = ROOT / "data" / "films_seed.json"
KZ_EXAMPLE = ROOT / "data" / "films_kz_example.json"
SNAPSHOT = ROOT / "data" / "wikidata_snapshot.json"
OUT = ROOT / "films.json"

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "kinomaniac-course-project/0.1 (educational script)"

# Жанр Wikidata (русская метка) -> жанры каталога. Метки, которых нет в
# таблице (например «фильм-тайна» или «эпический фильм»), не переносятся.
GENRES = {
    "драматический фильм": ["драма"],
    "психологический драматический фильм": ["драма"],
    "процессуальная драма": ["драма"],
    "комедийный фильм": ["комедия"],
    "комедийная драма": ["комедия", "драма"],
    "трагикомедия": ["комедия", "драма"],
    "чёрная комедия": ["комедия"],
    "чёрный юмор": ["комедия"],
    "сатира": ["комедия"],
    "романтическая комедия": ["комедия", "мелодрама"],
    "криминальная комедия": ["криминал", "комедия"],
    "мелодрама": ["мелодрама"],
    "романтический фильм": ["мелодрама"],
    "научно-фантастический фильм": ["фантастика"],
    "твёрдая научная фантастика": ["фантастика"],
    "артхаусный научно-фантастический фильм": ["фантастика"],
    "научно-фантастический экшн": ["фантастика", "боевик"],
    "приключенческая фантастика": ["фантастика", "приключения"],
    "юмористическая научная фантастика": ["фантастика", "комедия"],
    "фильм о путешествиях во времени": ["фантастика"],
    "антиутопический фильм": ["фантастика"],
    "постапокалиптический фильм": ["фантастика"],
    "апокалиптический фильм": ["фантастика"],
    "киберпанк": ["фантастика"],
    "фэнтезийный фильм": ["фэнтези"],
    "фэнтезийная манга или аниме": ["фэнтези"],
    "фильм ужасов": ["ужасы"],
    "психологический фильм ужасов": ["ужасы"],
    "фильм ужасов о сверхъестественном": ["ужасы"],
    "комедия ужасов": ["ужасы", "комедия"],
    "фильм-триллер": ["триллер"],
    "психологический фильм-триллер": ["триллер"],
    "технотриллер": ["триллер"],
    "экшен-триллер": ["боевик", "триллер"],
    "криминальный фильм": ["криминал"],
    "криминальная драма": ["криминал", "драма"],
    "криминальный триллер": ["криминал", "триллер"],
    "гангстерский фильм": ["криминал"],
    "неонуар": ["криминал"],
    "нуар": ["криминал"],
    "фильм-ограбление": ["криминал"],
    "боевик": ["боевик"],
    "приключенческий фильм": ["приключения"],
    "робинзонада": ["приключения"],
    "семейный фильм": ["семейный"],
    "детский фильм": ["семейный"],
    "музыкальный фильм": ["мюзикл"],
    "танцевальный фильм": ["мюзикл"],
    "вестерн": ["вестерн"],
    "спагетти-вестерн": ["вестерн"],
    "ревизионистский вестерн": ["вестерн"],
    "исторический фильм": ["исторический"],
    "историческая драма": ["исторический", "драма"],
    "исторический драматический фильм": ["исторический", "драма"],
    "военный фильм": ["военный"],
    "биографический фильм": ["биография"],
    "детективный фильм": ["детектив"],
    "спортивный фильм": ["спорт"],
    "документальный фильм": ["документальный"],
    "анимационный фильм": ["мультфильм"],
}
ANIMATED = {"Q202866", "Q29168811", "Q20650540"}  # анимационный фильм, аниме
# В каталоге не больше трёх жанров: у Wikidata их бывает до девяти, а каждый
# лишний жанр — токены в промпте. Остаются самые различающие, общая «драма»
# в конце очереди.
MAX_GENRES = 3
GENRE_ORDER = ["мультфильм", "семейный", "ужасы", "вестерн", "мюзикл",
               "комедия", "фантастика", "мелодрама", "криминал",
               "исторический", "военный", "биография", "документальный",
               "спорт", "детектив", "фэнтези", "боевик", "триллер",
               "приключения", "драма"]
COUNTRIES = {"Республика Корея": "Южная Корея",
             "Соединённые Штаты Америки": "США"}
LANGUAGES = {"амслен": "американский жестовый"}
MINUTES_PER_UNIT = {"Q7727": 1, "Q11574": 1 / 60, "Q25235": 60}

QUERY = """
SELECT ?key ?film ?title ?date ?dur ?unit ?lang ?country ?genre ?inst WHERE {
  { VALUES ?key { %(imdb)s } ?film wdt:P345 ?key. }
  UNION
  { VALUES ?film { %(qids)s } BIND(STRAFTER(STR(?film), "entity/") AS ?key) }
  OPTIONAL { ?film rdfs:label ?title FILTER(LANG(?title) = "ru") }
  OPTIONAL { ?film wdt:P577 ?date }
  OPTIONAL { ?film p:P2047 ?st. ?st wikibase:rank ?rank
             FILTER(?rank != wikibase:DeprecatedRank)
             ?st psv:P2047 [ wikibase:quantityAmount ?dur;
                             wikibase:quantityUnit ?unit ] }
  OPTIONAL { ?film wdt:P364/rdfs:label ?lang FILTER(LANG(?lang) = "ru") }
  OPTIONAL { ?film wdt:P495/rdfs:label ?country FILTER(LANG(?country) = "ru") }
  OPTIONAL { ?film wdt:P136/rdfs:label ?genre FILTER(LANG(?genre) = "ru") }
  OPTIONAL { ?film wdt:P31 ?i. BIND(STRAFTER(STR(?i), "entity/") AS ?inst) }
}"""


def fetch(seed):
    imdb = " ".join(f'"{x["imdb"]}"' for x in seed if "imdb" in x)
    qids = " ".join(f"wd:{x['wikidata']}" for x in seed if "wikidata" in x)
    url = ENDPOINT + "?" + urllib.parse.urlencode(
        {"query": QUERY % {"imdb": imdb, "qids": qids}, "format": "json"})
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as answer:
        rows = json.load(answer)["results"]["bindings"]
    raw = {}
    for row in rows:
        value = {k: v["value"] for k, v in row.items()}
        item = raw.setdefault(value["key"], {
            "wikidata": value["film"].rsplit("/", 1)[-1], "title": None,
            "dates": set(), "durations": set(), "languages": set(),
            "countries": set(), "genres": set(), "instance_of": set()})
        item["title"] = value.get("title") or item["title"]
        for field, key in [("dates", "date"), ("languages", "lang"),
                           ("countries", "country"), ("genres", "genre"),
                           ("instance_of", "inst")]:
            if key in value:
                item[field].add(value[key])
        if "dur" in value:
            unit = value["unit"].rsplit("/", 1)[-1]
            item["durations"].add((float(value["dur"]), unit))
    return raw


def normalize(entry, item):
    durations = [amount * MINUTES_PER_UNIT[unit]
                 for amount, unit in item["durations"]
                 if unit in MINUTES_PER_UNIT]
    years = [int(d[:4]) for d in item["dates"] if d[:4].isdigit()]
    if entry.get("genres"):
        genres = set(entry["genres"])
    else:
        genres = {g for label in item["genres"] for g in GENRES.get(label, [])}
        if item["instance_of"] & ANIMATED:
            genres.add("мультфильм")
    film = {
        "id": entry["id"],
        "title": item["title"],
        "year": min(years) if years else None,
        "minutes": round(max(durations)) if durations else None,
        "genres": sorted(genres, key=GENRE_ORDER.index)[:MAX_GENRES],
        "countries": sorted(COUNTRIES.get(c, c) for c in item["countries"]),
        "languages": sorted(LANGUAGES.get(x, x).removesuffix(" язык")
                            for x in item["languages"]),
        "description": entry["description"],
        "source": f"https://www.wikidata.org/wiki/{item['wikidata']}",
    }
    problems = [k for k, v in film.items() if v in (None, [], "")]
    return film, problems


def main():
    seed = json.loads(SEED.read_text(encoding="utf-8"))
    examples = {f["id"]: f for f in
                json.loads(KZ_EXAMPLE.read_text(encoding="utf-8"))}
    raw = fetch([entry for entry in seed if not entry.get("example")])
    films, snapshot, failed = [], {}, []
    for entry in seed:
        if entry.get("example"):  # из раздатки: всё как есть, кроме описания
            films.append({**examples[entry["id"]],
                          "description": entry["description"]})
            continue
        key = entry.get("imdb") or entry.get("wikidata")
        item = raw.get(key)
        if item is None:
            failed.append(f"{entry['id']}: {key} не найден в Wikidata")
            continue
        film, problems = normalize(entry, item)
        if problems:
            failed.append(f"{entry['id']} {film['title']}: нет {problems}")
            continue
        films.append(film)
        snapshot[entry["id"]] = {
            k: sorted(v) if isinstance(v, set) else v for k, v in item.items()}
        snapshot[entry["id"]]["key"] = key
        if "genres_note" in entry:
            snapshot[entry["id"]]["genres_note"] = entry["genres_note"]
    if failed:
        print("Не собраны:\n  " + "\n  ".join(failed))
        return 1
    ids = [f["id"] for f in films]
    assert len(ids) == len(set(ids)), "повтор id"
    OUT.write_text(json.dumps(films, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    SNAPSHOT.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1)
                        + "\n", encoding="utf-8")
    kz = sum("Казахстан" in f["countries"] for f in films)
    print(f"films.json: {len(films)} фильмов, казахстанских {kz}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
