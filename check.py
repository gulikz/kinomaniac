"""Прогон набора queries.json через pick и итог.

    uv run check.py                    # модель из .env (по умолчанию qwen3.5:4b)
    uv run check.py --model qwen3:8b
    uv run check.py --verbose          # печатать ответы pick целиком

Печатает исходы ok / no_match / invalid, сколько чужих id поймала проверка
кодом и сколько запросов с ожиданием пройдено. Каждый вызов модели пишет
в calls.jsonl сама функция pick.
"""

import argparse
import contextlib
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import kino

QUERIES_PATH = Path(__file__).resolve().parent / "queries.json"
MAIN_OUTCOMES = ("ok", "no_match", "invalid")


def passed(outcome, ids, expect):
    """Выполнено ли ожидание запроса; None, если ожидания нет.

    Отличает «модель ответила без ошибки» от «модель подобрала верный фильм»:
    исход ok ещё не успех. Ожидание no_match выполнено только при исходе
    no_match. Иначе нужен исход ok, хотя бы один id из must (если must задан)
    и ни одного id из forbid.
    """
    if not expect:
        return None
    if expect.get("no_match"):
        return outcome == "no_match"
    shown = {str(i) for i in ids}
    must = {str(i) for i in expect.get("must", [])}
    forbid = {str(i) for i in expect.get("forbid", [])}
    return (outcome == "ok" and (not must or bool(must & shown))
            and not forbid & shown)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="модель (по умолчанию из .env)")
    parser.add_argument("--verbose", action="store_true",
                        help="печатать ответы pick целиком")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    client, model, options = kino.make_client(args.model)
    films = kino.load_films()
    titles = {str(f["id"]): f["title"] for f in films}
    items = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    print(f"Модель: {model}, запросов: {len(items)}, фильмов в каталоге: "
          f"{len(films)}\n")

    start = len(kino.read_journal())
    started = time.perf_counter()
    outcomes, verdicts, failed = Counter(), [], []
    for n, item in enumerate(items, 1):
        query, expect = item["query"], item.get("expect")
        if args.verbose:
            print(f"--- {query}")
            outcome, ids = kino.pick(client, model, query, films, **options)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                outcome, ids = kino.pick(client, model, query, films,
                                         **options)
        verdict = passed(outcome, ids, expect)
        outcomes[outcome] += 1
        verdicts.append(verdict)
        shown = "; ".join(titles[str(i)] for i in ids) or "—"
        mark = {True: "пройден", False: "НЕ ПРОЙДЕН", None: "без ожидания"}
        print(f"{n:2}. {query}\n    {outcome}: {shown}  [{mark[verdict]}]")
        if verdict is False:
            failed.append(f"«{query}»: {outcome}, показаны "
                          f"{[str(i) for i in ids]}, ожидание {expect}")
    seconds = time.perf_counter() - started

    rows = kino.read_journal()[start:]
    alien = sum(len(r.get("rejected") or []) for r in rows)
    counts = {k: outcomes[k] for k in MAIN_OUTCOMES}
    counts.update({k: v for k, v in outcomes.items() if k not in counts})
    judged = [v for v in verdicts if v is not None]
    print(f"\nМодель: {model}")
    print(f"Время: {seconds:.0f} с, в среднем {seconds / len(items):.1f} с "
          "на запрос")
    print(f"Исходы: {counts}")
    print(f"Чужих id поймано: {alien}")
    print(f"Пройдено: {sum(judged)} из {len(judged)} запросов с ожиданием")
    if failed:
        print("Не пройдены:\n  " + "\n  ".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
