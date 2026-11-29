"""Итог журнала calls.jsonl: исходы, токены, цена и время по моделям.

    uv run show.py
    uv run show.py --model qwen3.5:4b
    uv run show.py --price-in 0.25 --price-out 2   # во что обошлись бы
                                                   # те же токены в облаке

Цена берётся из поля usd журнала (pick считает её по таблице PRICES в
kino.py). Флаги --price-in и --price-out (доллары за миллион токенов)
пересчитывают те же токены по чужой цене: так видно, сколько стоил бы
запрос на облачной модели.
"""

import argparse
import sys
from collections import Counter, defaultdict
from statistics import mean

import kino


def tokens(rows, key):
    return [r["usage"][key] for r in rows
            if isinstance(r.get("usage"), dict)
            and isinstance(r["usage"].get(key), int)]


def report(model, rows, price_in=None, price_out=None):
    outcomes = Counter(r.get("outcome") for r in rows)
    prompt, completion = tokens(rows, "prompt_tokens"), tokens(
        rows, "completion_tokens")
    usd = [r["usd"] for r in rows if isinstance(r.get("usd"), (int, float))]
    seconds = [r["seconds"] for r in rows
               if isinstance(r.get("seconds"), (int, float))]
    rejected = sum(len(r.get("rejected") or []) for r in rows)
    queries = sum(r.get("step", "choice") != "filters" for r in rows)
    print(f"\nМодель: {model}")
    print(f"  Вызовов: {len(rows)}, запросов: {queries}")
    print(f"  Исходы: {dict(outcomes.most_common())}")
    print(f"  Отклонено чужих id: {rejected}")
    if prompt:
        print(f"  Токены: вход {sum(prompt)}, выход {sum(completion)}; "
              f"на вызов в среднем вход {mean(prompt):.0f}, "
              f"выход {mean(completion or [0]):.0f}")
    if usd:
        print(f"  Цена: всего ${sum(usd):.4f}, на запрос "
              f"${sum(usd) / max(queries, 1):.6f}")
    else:
        print("  Цена: неизвестна (модели нет в PRICES в kino.py)")
    if price_in is not None and prompt:
        total = (sum(prompt) * price_in
                 + sum(completion) * (price_out or 0)) / 1_000_000
        print(f"  По цене ${price_in}/${price_out or 0} за млн токенов: "
              f"всего ${total:.4f}, на запрос ${total / max(queries, 1):.6f}")
    if seconds:
        print(f"  Время: в среднем {mean(seconds):.1f} с, "
              f"максимум {max(seconds):.1f} с")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="показать только эту модель")
    parser.add_argument("--price-in", type=float,
                        help="пересчёт: $ за миллион входных токенов")
    parser.add_argument("--price-out", type=float,
                        help="пересчёт: $ за миллион выходных токенов")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = kino.read_journal()
    if args.model:
        rows = [r for r in rows if r.get("model") == args.model]
    if not rows:
        print("Журнал пуст: сначала запустите kino.py или check.py")
        return 1
    by_model = defaultdict(list)
    for row in rows:
        by_model[row.get("model")].append(row)
    print(f"Журнал {kino.LOG_PATH.name}: {len(rows)} строк, "
          f"с {rows[0].get('ts')} по {rows[-1].get('ts')}")
    for model, group in by_model.items():
        report(model, group, args.price_in, args.price_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
