"""ЛР 3. Простые сортировки и QuickSort с рандомизацией.

Запуск: python lab03-simple-sorts-quicksort-starter.py --variant N
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bubble_sort(a: list) -> tuple[list, int, int]:
    """Сортировка пузырьком.

    Сложность: O(n) в лучшем случае (упорядоченный вход, досрочный выход),
    O(n²) в среднем и худшем случаях; память O(n) под копию, стабильная.
    """
    arr = list(a)
    comparisons = 0
    exchanges = 0
    n = len(arr)
    for i in range(n - 1):
        swapped = False
        for j in range(n - 1 - i):
            comparisons += 1
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                exchanges += 1
                swapped = True
        if not swapped:
            break
    return arr, comparisons, exchanges


def insertion_sort(a: list) -> tuple[list, int, int]:
    """Сортировка вставками.

    Лучший случай (отсортированный вход): O(n) сравнений, 0 перемещений.
    Худший случай (обратный порядок): O(n²) сравнений и перемещений.
    Средний случай: O(n²). Память O(n) под копию, стабильная.
    """
    arr = list(a)
    comparisons = 0
    moves = 0
    n = len(arr)
    for i in range(1, n):
        key_item = arr[i]
        j = i - 1
        while j >= 0:
            comparisons += 1
            if arr[j] > key_item:
                arr[j + 1] = arr[j]
                moves += 1
                j -= 1
            else:
                break
        arr[j + 1] = key_item
    return arr, comparisons, moves


def selection_sort(a: list) -> tuple[list, int, int]:
    """Сортировка выбором.

    Сложность: Θ(n²) сравнений на любом входе (n(n−1)/2), обменов не более
    n−1; память O(n) под копию, нестабильная.
    """
    arr = list(a)
    comparisons = 0
    exchanges = 0
    n = len(arr)
    for i in range(n - 1):
        min_idx = i
        for j in range(i + 1, n):
            comparisons += 1
            if arr[j] < arr[min_idx]:
                min_idx = j
        if min_idx != i:
            arr[i], arr[min_idx] = arr[min_idx], arr[i]
            exchanges += 1
    return arr, comparisons, exchanges


def _quick_sort_range(arr: list, lo: int, hi: int, rng: random.Random) -> None:
    while hi - lo > 1:
        pivot = arr[rng.randrange(lo, hi)]
        lt = lo
        i = lo
        gt = hi
        while i < gt:
            if arr[i] < pivot:
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif arr[i] > pivot:
                gt -= 1
                arr[gt], arr[i] = arr[i], arr[gt]
            else:
                i += 1
        if lt - lo < hi - gt:
            _quick_sort_range(arr, lo, lt, rng)
            lo = gt
        else:
            _quick_sort_range(arr, gt, hi, rng)
            hi = lt


def quick_sort(a: list, rng: random.Random | None = None) -> list:
    """QuickSort с выбором опорного через rng.randrange. Возвращает новый список.

    Сложность: O(n log n) в среднем и ожидаемом случае, O(n²) в худшем;
    рандомизация опорного делает худший случай маловероятным. Трёхстороннее
    разбиение эффективно при большом числе равных ключей. Реализация in-place
    на копии входа, поэтому нестабильная.
    """
    if rng is None:
        rng = random.Random()
    arr = list(a)
    _quick_sort_range(arr, 0, len(arr), rng)
    return arr


class _Item:
    """Пара (ключ, метка) для демонстрации стабильности сортировок."""

    __slots__ = ("key", "label")

    def __init__(self, key: int, label: str) -> None:
        self.key = key
        self.label = label

    def __lt__(self, other: _Item) -> bool:
        return self.key < other.key

    def __gt__(self, other: _Item) -> bool:
        return self.key > other.key

    def __repr__(self) -> str:
        return f"({self.key}, {self.label!r})"


def stability_demo() -> None:
    """Показать, какие из четырёх сортировок стабильны."""
    base = [
        _Item(2, "a"), _Item(1, "b"), _Item(2, "c"), _Item(1, "d"),
        _Item(3, "e"), _Item(2, "f"), _Item(1, "g"), _Item(3, "h"),
    ]
    original_orders: dict[int, list[str]] = {}
    for item in base:
        original_orders.setdefault(item.key, []).append(item.label)

    cases = [
        ("bubble_sort", lambda items: bubble_sort(items)[0]),
        ("insertion_sort", lambda items: insertion_sort(items)[0]),
        ("selection_sort", lambda items: selection_sort(items)[0]),
        ("quick_sort", lambda items: quick_sort(items, random.Random(0))),
    ]
    print("\nДемонстрация стабильности на парах (ключ, метка):")
    print(f"  исходный порядок: {base}")
    for name, fn in cases:
        result = fn(list(base))
        labels: dict[int, list[str]] = {}
        for item in result:
            labels.setdefault(item.key, []).append(item.label)
        stable = labels == original_orders
        print(f"  {name:<15} {result} -> {'стабильная' if stable else 'нестабильная'}")


def make_inputs(n: int, seed: int) -> dict[str, list[int]]:
    """Три класса входов размера n: упорядоченный, случайный, обратный."""
    rng = random.Random(seed + n)
    data = [rng.randint(-1_000_000, 1_000_000) for _ in range(n)]
    return {
        "упорядоченный": sorted(data),
        "случайный": data,
        "обратный": sorted(data, reverse=True),
    }


ALGORITHMS = {
    "bubble_sort": lambda a: bubble_sort(a)[0],
    "insertion_sort": lambda a: insertion_sort(a)[0],
    "selection_sort": lambda a: selection_sort(a)[0],
    "quick_sort": lambda a: quick_sort(a, random.Random(0)),
}


def is_sorted(a: list) -> bool:
    """Инвариант 1: неубывающий порядок элементов."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_algorithm(fn) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],
        [7],
        [5, 5, 5, 5],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
    ]
    for a in boundary:
        res = fn(list(a))
        expect(isinstance(res, list), f"на {a} возвращён {type(res).__name__}, а не список")
        expect(is_sorted(res), f"нарушен порядок на {a}: получено {res}")
        expect(sorted(res) == sorted(a), f"не перестановка входа {a}: получено {res}")

    rng = random.Random(0)
    for _ in range(300):
        a = [rng.randint(-100, 100) for _ in range(rng.randint(0, 80))]
        res = fn(list(a))
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_counters() -> None:
    """Счётчики сравнений и обменов/перемещений согласуются с теорией."""
    _, comparisons, _ = selection_sort([3, 1, 2, 5, 4])
    expect(comparisons == 10,
           f"selection_sort: неверный счётчик сравнений — {comparisons}, ожидалось 10")
    _, comparisons, exchanges = bubble_sort([1, 2, 3, 4])
    expect(comparisons == 3 and exchanges == 0, "bubble_sort: лучший случай")
    _, comparisons, exchanges = bubble_sort([4, 3, 2, 1])
    expect(comparisons == 6 and exchanges == 6, "bubble_sort: худший случай")
    _, comparisons, moves = insertion_sort([1, 2, 3, 4])
    expect(comparisons == 3 and moves == 0, "insertion_sort: лучший случай")
    _, comparisons, moves = insertion_sort([4, 3, 2, 1])
    expect(comparisons == 6 and moves == 6, "insertion_sort: худший случай")
    _, comparisons, exchanges = selection_sort([1, 2, 3, 4])
    expect(comparisons == 6 and exchanges == 0, "selection_sort: упорядоченный вход")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = [(name, lambda fn=fn: check_algorithm(fn)) for name, fn in ALGORITHMS.items()]
    checks.append(("счётчики", check_counters))
    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except NotImplementedError as err:
            where = traceback.extract_tb(err.__traceback__)[-1].name
            print(f"  {name}: не реализовано — {where}")
            failed += 1
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:
            print(f"  {name}: ИСКЛЮЧЕНИЕ")
            traceback.print_exc(file=sys.stdout)
            failed += 1
        else:
            print(f"  {name}: OK")
    if failed:
        raise SystemExit(f"self_check: не пройдено разделов — {failed}; "
                         f"замеры выполняются только после всех проверок.")
    print("self_check: OK")


SIZES_QUADRATIC = [500, 1_000, 2_000, 4_000, 8_000]
SIZES_QUICK = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5


def bench(fn, data: list) -> float:
    """Медиана времени выполнения fn(копия data) по REPEATS запускам, с прогревом."""
    fn(list(data))
    times = []
    for _ in range(REPEATS):
        arg = list(data)
        t0 = time.perf_counter()
        fn(arg)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def log_log_slope(points: list[tuple[int, float]]) -> float:
    """Наклон log-log прямой — оценка показателя степени."""
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(t) for _, t in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum(
        (x - mx) ** 2 for x in xs
    )


def make_plots(results: dict[str, dict[str, list[tuple[int, float]]]]) -> None:
    """Log-log графики времени от n по трём классам входов."""
    out_dir = Path(__file__).resolve().parent
    class_titles = {
        "упорядоченный": "sorted",
        "случайный": "random",
        "обратный": "reversed",
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (cls, algorithms) in zip(axes, results.items()):
        for name, points in algorithms.items():
            ns = [n for n, _ in points]
            ts = [t for _, t in points]
            ax.loglog(
                ns, ts, marker="o",
                label=f"{name} (наклон {log_log_slope(points):.2f})",
            )
        ax.set_title(f"Вход: {cls}")
        ax.set_xlabel("n")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("время, с")
    fig.suptitle("Время сортировок в осях log-log")
    fig.tight_layout()
    fig.savefig(out_dir / "lab03-sorting.png", dpi=150)
    plt.close(fig)
    for cls, algorithms in results.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, points in algorithms.items():
            ns = [n for n, _ in points]
            ts = [t for _, t in points]
            ax.loglog(
                ns, ts, marker="o",
                label=f"{name} (наклон {log_log_slope(points):.2f})",
            )
        ax.set_title(f"Время сортировки: {class_titles.get(cls, cls)} (log-log)")
        ax.set_xlabel("n")
        ax.set_ylabel("время, с")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"lab03-{class_titles.get(cls, cls)}.png", dpi=150)
        plt.close(fig)


def run_benchmarks(seed: int) -> None:
    """Замеры всех алгоритмов на трёх классах входов."""
    plans = [
        ("bubble_sort", ALGORITHMS["bubble_sort"], SIZES_QUADRATIC),
        ("insertion_sort", ALGORITHMS["insertion_sort"], SIZES_QUADRATIC),
        ("selection_sort", ALGORITHMS["selection_sort"], SIZES_QUADRATIC),
        ("quick_sort", lambda a: quick_sort(a, random.Random(seed)), SIZES_QUICK),
    ]
    results: dict[str, dict[str, list[tuple[int, float]]]] = {}
    for name, fn, sizes in plans:
        print(f"\n{name}:")
        for n in sizes:
            for cls, data in make_inputs(n, seed).items():
                elapsed = bench(fn, data)
                results.setdefault(cls, {}).setdefault(name, []).append((n, elapsed))
                print(f"  n={n:>7}  вход={cls:<13} t={elapsed:.6f} c")
    print("\nНаклоны log-log:")
    for cls, algorithms in results.items():
        for name, points in algorithms.items():
            print(f"  {cls:<13} {name:<15} наклон={log_log_slope(points):.2f}")
    make_plots(results)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    stability_demo()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
