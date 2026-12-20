"""ЛР 6. Линейный, бинарный и интерполяционный поиск.

Запуск: python lab06-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import bisect
import random
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Линейный поиск первого вхождения key.

    Возвращает (индекс первого вхождения или -1, число сравнений ключей).
    Сложность: O(n) в худшем и среднем случаях, O(1) в лучшем; память O(1).
    """
    comparisons = 0
    for i in range(len(a)):
        comparisons += 1
        if a[i] == key:
            return i, comparisons
    return -1, comparisons


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Бинарный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Инвариант: если key есть в массиве, его индекс лежит в [lo, hi].
    Сложность: O(log n) в худшем и среднем случаях; память O(1).
    """
    lo = 0
    hi = len(a) - 1
    comparisons = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Интерполяционный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Позиция зонда: mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo]).
    Средняя сложность на равномерных данных: O(log log n); худший случай O(n).
    Память O(1).
    """
    if not a:
        return -1, 0
    lo = 0
    hi = len(a) - 1
    comparisons = 0
    comparisons += 1
    if key < a[lo]:
        return -1, comparisons
    comparisons += 1
    if key > a[hi]:
        return -1, comparisons
    while lo <= hi:
        if a[lo] == a[hi]:
            comparisons += 1
            if a[lo] == key:
                return lo, comparisons
            return -1, comparisons
        mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo])
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        if a[mid] < key:
            lo = mid + 1
            if lo > hi:
                break
            comparisons += 1
            if key < a[lo]:
                return -1, comparisons
        else:
            hi = mid - 1
            if lo > hi:
                break
            comparisons += 1
            if key > a[hi]:
                return -1, comparisons
    return -1, comparisons


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Отсортированный массив n ключей: uniform или exponential."""
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"неизвестное распределение: {distribution!r}")


def pick_keys(a: list[int], rng: random.Random, count: int,
              present: bool) -> list[int]:
    """count ключей для серии поисков: присутствующие из массива, отсутствующие вне его."""
    if present:
        return [a[rng.randrange(len(a))] for _ in range(count)]
    have = set(a)
    hi = (a[-1] if a else 0) + 2
    keys: list[int] = []
    while len(keys) < count:
        k = rng.randint(-hi, hi)
        if k not in have:
            keys.append(k)
    return keys


ALGORITHMS = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]


def self_check() -> None:
    """Граничные случаи + сверка с эталоном (оператор in, list.index, bisect)."""
    for name, fn in ALGORITHMS:
        assert fn([], 1) == (-1, 0), f"{name}: пустой массив"
        assert fn([7], 7)[0] == 0, f"{name}: один элемент, ключ найден"
        assert fn([7], 3)[0] == -1, f"{name}: один элемент, ключ отсутствует"
        a = [1, 3, 3, 5, 8, 13, 21]
        assert fn(a, 1)[0] == 0, f"{name}: первый элемент"
        assert fn(a, 21)[0] == len(a) - 1, f"{name}: последний элемент"
        assert fn(a, 4)[0] == -1, f"{name}: отсутствующий ключ внутри диапазона"
        assert fn(a, 100)[0] == -1, f"{name}: ключ вне диапазона"
        assert fn([5, 5, 5, 5, 5], 5)[0] in range(5), f"{name}: все элементы равны"
        assert fn([5, 5, 5, 5, 5], 4)[0] == -1, f"{name}: все равны, ключ меньше"
        assert fn([5, 5, 5, 5, 5], 6)[0] == -1, f"{name}: все равны, ключ больше"

    rng = random.Random(0)
    for _ in range(300):
        a = sorted(rng.randint(0, 60) for _ in range(rng.randint(1, 40)))
        key = rng.randint(-5, 65)
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        assert present == (key in a)
        for name, fn in ALGORITHMS:
            idx, cmp_count = fn(a, key)
            assert cmp_count >= 1, f"{name}: счётчик сравнений не ведётся"
            if present:
                assert idx != -1 and a[idx] == key, f"{name}: ключ не найден"
            else:
                assert idx == -1, f"{name}: найден отсутствующий ключ"
        if present:
            assert linear_search(a, key)[0] == a.index(key)
            idx_bin, _ = binary_search(a, key)
            assert idx_bin == bisect.bisect_left(a, key) or (
                0 <= idx_bin < len(a) and a[idx_bin] == key
            )
    print("self_check: OK")


SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5
N_KEYS = 200


def bench(fn, a: list[int], keys: list[int]) -> float:
    """Медиана времени одной серии поисков по REPEATS запускам, с прогревом."""
    for k in keys:
        fn(a, k)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for k in keys:
            fn(a, k)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def mean_comparisons(fn, a: list[int], keys: list[int]) -> float:
    """Среднее число сравнений ключей на один поиск."""
    return statistics.mean(fn(a, k)[1] for k in keys)


def make_plots(results: dict, out_dir: Path) -> None:
    """Строит графики сравнений и времени от n для каждого распределения."""
    styles = {"есть": "-", "нет": "--"}
    markers = {"linear": "o", "binary": "s", "interpolation": "^"}
    for distribution, groups in results.items():
        for metric, fname, ylabel in (
            ("comparisons", f"lab06-comparisons-{distribution}.png",
             "среднее число сравнений на поиск"),
            ("time", f"lab06-time-{distribution}.png",
             "время одной серии поисков, с"),
        ):
            fig, ax = plt.subplots(figsize=(9, 6))
            for label, algos in groups.items():
                for algo_name, data in algos.items():
                    points = data[metric]
                    ns = [p[0] for p in points]
                    ys = [p[1] for p in points]
                    ax.loglog(
                        ns, ys,
                        marker=markers.get(algo_name, "o"),
                        linestyle=styles.get(label, "-"),
                        label=f"{algo_name}, ключ {label}",
                    )
            ax.set_xlabel("n")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{distribution}: {ylabel} (log-log)")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / fname, dpi=150)
            plt.close(fig)


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    results: dict = {}
    for distribution in ("uniform", "exponential"):
        print(f"\nРаспределение: {distribution}")
        results[distribution] = {}
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                label = "есть" if present else "нет"
                group = results[distribution].setdefault(label, {})
                for name, fn in ALGORITHMS:
                    if name == "linear" and n > 30_000:
                        continue
                    comparisons = mean_comparisons(fn, a, keys)
                    elapsed = bench(fn, a, keys)
                    group.setdefault(name, {"comparisons": [], "time": []})
                    group[name]["comparisons"].append((n, comparisons))
                    group[name]["time"].append((n, elapsed))
                    print(
                        f"  n={n:>7}  ключ {label:<4}  {name:<13}"
                        f"  сравнений={comparisons:>10.1f}"
                        f"  t={elapsed:.6f} c"
                    )
    make_plots(results, Path(__file__).resolve().parent)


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
