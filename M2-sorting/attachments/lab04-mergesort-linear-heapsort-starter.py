"""ЛР 4. MergeSort, Counting, Radix и HeapSort: оценка производительности.

Запуск: python lab04-mergesort-linear-heapsort-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def merge(left: list, right: list, key) -> list:
    """Стабильное слияние двух отсортированных списков в новый список.

    Стабильность: при равенстве ключей элемент из left идёт раньше.
    Сложность: O(len(left) + len(right)) по времени и памяти.
    """
    result = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def merge_sort(a: list, key=lambda x: x) -> list:
    """MergeSort: возвращает новый отсортированный список.

    Сложность: O(n log n) по времени в любом случае, O(n) дополнительной
    памяти; сортировка стабильная.
    """
    if len(a) <= 1:
        return list(a)
    mid = len(a) // 2
    left = merge_sort(a[:mid], key)
    right = merge_sort(a[mid:], key)
    return merge(left, right, key)


def counting_sort(a: list[int], key_max: int) -> list[int]:
    """Устойчивая сортировка подсчётом: ключи — целые из диапазона [0, key_max].

    Схема: массив счётчиков -> префиксные суммы -> расстановка с конца.
    Время: O(n + k), память: O(n + k), где k = key_max + 1.
    """
    if not a:
        return []
    counts = [0] * (key_max + 1)
    for x in a:
        counts[x] += 1
    for i in range(1, key_max + 1):
        counts[i] += counts[i - 1]
    result = [0] * len(a)
    for x in reversed(a):
        counts[x] -= 1
        result[counts[x]] = x
    return result


def radix_sort_lsd(a: list[int]) -> list[int]:
    """RadixSort LSD по десятичным разрядам, неотрицательные целые.

    Поверх устойчивой поразрядной counting-сортировки: от младшего разряда
    к старшему. Сложность: O(d * (n + 10)), где d — число разрядов.
    """
    if not a:
        return []
    result = list(a)
    max_value = max(result)
    exp = 1
    while max_value // exp > 0:
        counts = [0] * 10
        for x in result:
            counts[(x // exp) % 10] += 1
        for i in range(1, 10):
            counts[i] += counts[i - 1]
        output = [0] * len(result)
        for x in reversed(result):
            digit = (x // exp) % 10
            counts[digit] -= 1
            output[counts[digit]] = x
        result = output
        exp *= 10
    return result


def sift_down(a: list[int], i: int, n: int) -> None:
    """Просейка вниз элемента i в куче a[0:n] (max-heap), на месте."""
    while True:
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2
        if left < n and a[left] > a[largest]:
            largest = left
        if right < n and a[right] > a[largest]:
            largest = right
        if largest == i:
            return
        a[i], a[largest] = a[largest], a[i]
        i = largest


def heap_sort(a: list[int]) -> None:
    """HeapSort in-place: сортирует список a на месте, без вспомогательного массива.

    Схема: построение max-кучи просейками вниз (снизу вверх, O(n)),
    затем обмен вершины с последним элементом и просейка.
    Сложность: O(n log n) по времени в любом случае, O(1) памяти.
    """
    n = len(a)
    for i in range(n // 2 - 1, -1, -1):
        sift_down(a, i, n)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sift_down(a, 0, end)


def quick_sort(a: list[int]) -> list[int]:
    """QuickSort с рандомизацией опорного элемента.

    Возвращает новый отсортированный список. Сложность: O(n log n)
    в среднем и ожидаемом случае, O(n^2) в худшем случае.
    """
    if len(a) <= 1:
        return list(a)
    pivot = a[random.randrange(len(a))]
    left = [x for x in a if x < pivot]
    middle = [x for x in a if x == pivot]
    right = [x for x in a if x > pivot]
    return quick_sort(left) + middle + quick_sort(right)


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def heap_sorted(a: list[int]) -> list[int]:
    """heap_sort сортирует на месте: проверяется тот список, который ему передали."""
    buf = list(a)
    heap_sort(buf)
    return buf


SORTS = {
    "merge_sort": lambda a: merge_sort(a),
    "counting_sort": lambda a: counting_sort(a, key_max=999),
    "radix_sort_lsd": lambda a: radix_sort_lsd(a),
    "heap_sort": lambda a: heap_sorted(a),
    "quick_sort": lambda a: quick_sort(a),
}


def check_sort(fn) -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],
        [7],
        [0],
        [5, 5, 5],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
    ]
    for a in boundary:
        res = fn(list(a))
        expect(isinstance(res, list), f"на {a} возвращён {type(res).__name__}, а не список")
        expect(res == sorted(a), f"на {a} получено {res}, ожидалось {sorted(a)}")

    rng = random.Random(0)
    for _ in range(300):
        a = [rng.randint(0, 999) for _ in range(rng.randint(0, 60))]
        res = fn(list(a))
        expect(sorted(res) == sorted(a), f"не перестановка входа {a}: получено {res}")
        expect(res == sorted(a), f"расходится с sorted() на {a}: получено {res}")


def check_extra() -> None:
    """Radix на многозначных числах, стабильность слияния и сохранность входа."""
    expect(
        radix_sort_lsd([170, 45, 75, 90, 802, 24, 2, 66])
        == [2, 24, 45, 66, 75, 90, 170, 802],
        "radix_sort_lsd: неверный порядок на многозначных числах",
    )
    expect(counting_sort([], key_max=10) == [], "counting_sort([]) должен вернуть []")
    expect(heap_sorted([]) == [], "heap_sort([]) должен оставить пустой список")
    rng = random.Random(0)
    pairs = [(rng.randint(0, 5), i) for i in range(100)]
    pairs_copy = list(pairs)
    got = merge_sort(pairs, key=lambda p: p[0])
    expect(
        got == sorted(pairs, key=lambda p: p[0]),
        "merge_sort нестабилен: при равных ключах нарушен исходный порядок номеров",
    )
    expect(pairs == pairs_copy, "merge_sort изменил входной список")
    a = [5, 1, 4, 2, 3]
    a_copy = list(a)
    expect(quick_sort(a) == [1, 2, 3, 4, 5], "quick_sort: неверный результат")
    expect(a == a_copy, "quick_sort изменил входной список")
    expect(counting_sort(a, key_max=5) == [1, 2, 3, 4, 5], "counting_sort: неверный результат")
    expect(a == a_copy, "counting_sort изменил входной список")
    expect(radix_sort_lsd(a) == [1, 2, 3, 4, 5], "radix_sort_lsd: неверный результат")
    expect(a == a_copy, "radix_sort_lsd изменил входной список")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = [(name, lambda fn=fn: check_sort(fn)) for name, fn in SORTS.items()]
    checks.append(("стабильность и дополнительные проверки", check_extra))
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


SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
SMALL_KEY_MAX = 100
WIDE_KEY_MAX = 10**9


def make_datasets(rng: random.Random, n: int) -> dict[str, list[int]]:
    """Массивы разных распределений и диапазонов ключей для размера n."""
    almost = list(range(n))
    for _ in range(max(1, n // 100)):
        i, j = rng.randrange(n), rng.randrange(n)
        almost[i], almost[j] = almost[j], almost[i]
    return {
        "random_wide": [rng.randint(0, WIDE_KEY_MAX) for _ in range(n)],
        "random_small": [rng.randint(0, SMALL_KEY_MAX) for _ in range(n)],
        "sorted": list(range(n)),
        "reversed": list(range(n, 0, -1)),
        "almost_sorted": almost,
    }


def bench(fn, data: list[int]) -> float:
    """Медиана времени fn на копии data по REPEATS запускам, с прогревом."""
    fn(list(data))
    times = []
    for _ in range(REPEATS):
        buf = list(data)
        t0 = time.perf_counter()
        fn(buf)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def make_plots(results: dict[str, dict[str, dict[int, float]]]) -> None:
    """Строит log-log графики времени от n по каждому распределению."""
    out_dir = Path(__file__).resolve().parent
    markers = ["o", "s", "^", "D", "v", "P"]
    for dist_name, algos in results.items():
        fig, ax = plt.subplots(figsize=(9, 6))
        for (algo_name, times), marker in zip(algos.items(), markers):
            ns = sorted(times)
            ts = [times[n] for n in ns]
            ax.loglog(ns, ts, marker + "-", label=algo_name)
        ax.set_xlabel("n")
        ax.set_ylabel("время, с")
        ax.set_title(f"Время сортировки: {dist_name} (log-log)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"lab04-{dist_name}.png", dpi=150)
        plt.close(fig)


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    algorithms = [
        ("merge_sort", merge_sort),
        ("counting_sort", lambda a: counting_sort(a, key_max=max(a, default=0))),
        ("radix_sort_lsd", radix_sort_lsd),
        ("heap_sort", heap_sort),
        ("quick_sort (ЛР 3)", quick_sort),
        ("sorted() (эталон)", sorted),
    ]
    results: dict[str, dict[str, dict[int, float]]] = {}
    for n in SIZES:
        datasets = make_datasets(rng, n)
        print(f"\nn = {n}:")
        for dist_name, data in datasets.items():
            print(f"  распределение {dist_name}:")
            for algo_name, fn in algorithms:
                if algo_name == "counting_sort" and dist_name == "random_wide":
                    print(f"    {algo_name:>18}: пропуск (диапазон ключей)")
                    continue
                elapsed = bench(fn, data)
                results.setdefault(dist_name, {}).setdefault(algo_name, {})[n] = elapsed
                print(f"    {algo_name:>18}: t = {elapsed:.6f} c")
    make_plots(results)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
