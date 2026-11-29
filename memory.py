"""Опыт с памятью модели: год и длительность 10 фильмов без каталога.

    uv run memory.py                 # модель из .env (по умолчанию qwen3.5:4b)
    uv run memory.py --model qwen3:8b

Модель спрашивают по одному фильму: в промпте только название и страна,
каталога нет. Ответ сверяется с films.json кодом. Итог дописывается в
memory.json, чтобы числа в README можно было проверить.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import openai
import pydantic
from pydantic import BaseModel

import kino

OUT_PATH = Path(__file__).resolve().parent / "memory.json"
SAMPLE_SIZE = 10
TOLERANCE = 5  # минут: разница версий фильма, а не ошибка памяти


class Recall(BaseModel):
    year: int
    minutes: int


def sample(films, n=SAMPLE_SIZE):
    """Каждый k-й фильм каталога: выбор без подгонки и одинаковый у всех."""
    return films[::max(len(films) // n, 1)][:n]


def ask(client, model, film, options):
    countries = ", ".join(film.get("countries") or [])
    prompt = (f"Фильм «{film['title']}» ({countries}). В каком году он вышел "
              "и сколько минут длится? Ответь двумя числами.")
    completion = client.chat.completions.parse(
        model=model, messages=[{"role": "user", "content": prompt}],
        response_format=Recall, **options)
    return completion.choices[0].message.parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="модель (по умолчанию из .env)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    client, model, options = kino.make_client(args.model)
    rows = []
    print(f"Модель: {model}\n{'фильм':34} {'каталог':>12} {'модель':>12}")
    for film in sample(kino.load_films()):
        row = {"id": film["id"], "title": film["title"],
               "catalog": {"year": film["year"], "minutes": film["minutes"]}}
        try:
            recall = ask(client, model, film, options)
        except (openai.OpenAIError, pydantic.ValidationError) as error:
            row["error"] = str(error)[:200]
            rows.append(row)
            print(f"{film['title'][:34]:34} ошибка: {row['error'][:60]}")
            continue
        if recall is None:  # отказ модели
            row["error"] = "refusal"
            rows.append(row)
            print(f"{film['title'][:34]:34} отказ модели")
            continue
        row["model"] = {"year": recall.year, "minutes": recall.minutes}
        row["year_ok"] = recall.year == film["year"]
        row["minutes_ok"] = recall.minutes == film["minutes"]
        row["minutes_diff"] = recall.minutes - film["minutes"]
        rows.append(row)
        marks = ("" if row["year_ok"] else " год!") + (
            "" if row["minutes_ok"] else " мин!")
        print(f"{film['title'][:34]:34} {film['year']:>5} {film['minutes']:>4} мин"
              f" {recall.year:>5} {recall.minutes:>4} мин{marks}")

    answered = [r for r in rows if "model" in r]
    wrong_year = sum(not r["year_ok"] for r in answered)
    wrong_minutes = sum(not r["minutes_ok"] for r in answered)
    far_minutes = sum(abs(r["minutes_diff"]) > TOLERANCE for r in answered)
    wrong_films = sum(not (r["year_ok"] and r["minutes_ok"]) for r in answered)
    summary = {"films": len(rows), "answered": len(answered),
               "films_with_mismatch": wrong_films, "wrong_year": wrong_year,
               "wrong_minutes": wrong_minutes,
               f"minutes_off_by_more_than_{TOLERANCE}": far_minutes}
    print(f"\nРасхождений с каталогом: {wrong_films} фильмов из "
          f"{len(answered)} (год неверен у {wrong_year}, длительность у "
          f"{wrong_minutes}, из них больше чем на {TOLERANCE} мин у "
          f"{far_minutes})")

    runs = json.loads(OUT_PATH.read_text("utf-8")) if OUT_PATH.exists() else []
    runs.append({"ts": datetime.now().isoformat(timespec="seconds"),
                 "model": model, "options": options, "summary": summary,
                 "films": rows})
    OUT_PATH.write_text(json.dumps(runs, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
