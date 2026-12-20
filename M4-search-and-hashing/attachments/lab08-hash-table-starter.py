"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием.

Запуск: python lab08-hash-table-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import string
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = 31


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по модулю mod.

    h(s) = (s[0]·P^(k-1) + s[1]·P^(k-2) + … + s[k-1]) mod mod,
    где s[i] — код символа (ord). Схема Горнера: O(len(key)).
    """
    h = 0
    for ch in key:
        h = (h * P + ord(ch)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: только первый символ ключа."""
    return (ord(key[0]) if key else 0) % mod


class HashTable:
    """Хеш-таблица: бакеты — списки пар (ключ, значение) (отдельные цепочки).

    Инварианты (проверяются в check_invariants):
      1) каждая пара лежит в бакете с индексом hash_fn(ключ, число бакетов);
      2) сумма длин всех цепочек равна len(таблицы);
      3) ключи внутри таблицы не повторяются.
    """

    INITIAL_CAPACITY = 8

    def __init__(self, capacity: int = INITIAL_CAPACITY, hash_fn=poly_hash,
                 max_load_factor: float = 0.75) -> None:
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки α = размер / число бакетов."""
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        """Вставить пару или обновить значение существующего ключа.

        Средняя сложность: O(1 + α) при равномерном хешировании; после
        вставки нового ключа при α > max_load_factor выполняется rehash.
        """
        bucket = self._buckets[self._bucket_index(key)]
        for i, (existing_key, _existing_value) in enumerate(bucket):
            if existing_key == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        """Вернуть значение по ключу или default, если ключа нет."""
        for existing_key, value in self._buckets[self._bucket_index(key)]:
            if existing_key == key:
                return value
        return default

    def delete(self, key: str) -> None:
        """Удалить ключ; если ключа нет — возбудить KeyError."""
        bucket = self._buckets[self._bucket_index(key)]
        for i, (existing_key, _value) in enumerate(bucket):
            if existing_key == key:
                del bucket[i]
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        """Удвоить число бакетов и заново распределить все пары."""
        old_buckets = self._buckets
        self._buckets = [[] for _ in range(len(old_buckets) * 2)]
        for bucket in old_buckets:
            for key, value in bucket:
                self._buckets[self._bucket_index(key)].append((key, value))

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек — сырьё для гистограммы."""
        return [len(bucket) for bucket in self._buckets]


def check_invariants(table: HashTable) -> None:
    """Программная проверка инвариантов таблицы (см. docstring HashTable)."""
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            assert table._hash_fn(key, n_buckets) == i, \
                f"ключ {key!r} лежит не в своём бакете"
            assert key not in seen, f"ключ {key!r} встречается дважды"
            seen.add(key)
    assert sum(table.chain_lengths()) == len(table), \
        "сумма длин цепочек не равна размеру таблицы"


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def self_check() -> None:
    """Граничные и типовые случаи + сверка поведения с эталоном dict."""
    t = HashTable()
    assert len(t) == 0
    assert t.get("нет") is None
    t.put("a", 1)
    t.put("a", 2)
    assert len(t) == 1 and t.get("a") == 2
    t.delete("a")
    assert len(t) == 0
    try:
        t.delete("a")
        raise AssertionError("delete отсутствующего ключа обязан дать KeyError")
    except KeyError:
        pass

    t = HashTable()
    for i in range(7):
        t.put(f"k{i}", i)
    assert len(t) == 7 and len(t._buckets) == 16
    for i in range(7):
        assert t.get(f"k{i}") == i
    check_invariants(t)

    rng = random.Random(0)
    for key in random_keys(rng, 100):
        t.put(key, 0)
    assert len(t) == 107 and t.load_factor <= t._max_load_factor
    check_invariants(t)

    t, etalon = HashTable(), {}
    keys = random_keys(rng, 40)
    for _ in range(2000):
        key, op = rng.choice(keys), rng.random()
        if op < 0.5:
            value = rng.randint(0, 999)
            t.put(key, value)
            etalon[key] = value
        elif op < 0.8:
            assert t.get(key, -1) == etalon.get(key, -1)
        elif key in etalon:
            t.delete(key)
            del etalon[key]
        assert len(t) == len(etalon)
    check_invariants(t)

    bad = HashTable(capacity=8, hash_fn=bad_hash, max_load_factor=float("inf"))
    for i in range(100):
        bad.put(f"user_{i}", i)
    check_invariants(bad)
    assert len(bad) == 100 and bad.get("user_50") == 50
    bad.delete("user_50")
    assert bad.get("user_50") is None and len(bad) == 99
    check_invariants(bad)
    print("self_check: OK")


def chain_length_experiment(seed: int, n_keys: int = 2000, capacity: int = 512) -> None:
    """Распределение длин цепочек: poly_hash против bad_hash на одном наборе ключей."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    lengths_by_fn: dict[str, list[int]] = {}
    for name, fn in [("poly_hash", poly_hash), ("bad_hash", bad_hash)]:
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        lengths_by_fn[name] = lengths
        non_empty = sum(1 for value in lengths if value > 0)
        print(
            f"{name}: max цепочка = {max(lengths)}, "
            f"пустых бакетов = {lengths.count(0)} из {capacity}, "
            f"непустых = {non_empty}, средняя длина = {statistics.mean(lengths):.2f}"
        )

    out_dir = Path(__file__).resolve().parent
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, name in zip(axes, ("poly_hash", "bad_hash")):
        lengths = lengths_by_fn[name]
        max_len = max(lengths)
        ax.hist(lengths, bins=range(0, max_len + 2), align="left", rwidth=0.85)
        ax.set_yscale("log")
        ax.set_xlabel("длина цепочки")
        ax.set_ylabel("число бакетов (лог. шкала)")
        ax.set_title(
            f"{name}: max={max_len}, пустых={lengths.count(0)}/{capacity}"
        )
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Распределение длин цепочек при α ≈ 3.9 (n = 2000, 512 бакетов)")
    fig.tight_layout()
    fig.savefig(out_dir / "lab08-chain-histogram.png", dpi=150)
    plt.close(fig)


ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]
CAPACITY = 4096
N_PROBES = 1000
REPEATS = 5


def bench(fn) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    """Среднее время get и put при разных α + сравнение со встроенным dict."""
    rng = random.Random(seed)
    results: dict[str, dict[str, list[float]]] = {
        "table_get": {"alpha": [], "time": []},
        "dict_get": {"alpha": [], "time": []},
        "table_put": {"alpha": [], "time": []},
        "dict_put": {"alpha": [], "time": []},
    }
    print("\nсреднее время операций, мкс/операция:")
    print(f"{'α':>5} {'n':>6} {'get HT':>10} {'get dict':>10} {'put HT':>10} {'put dict':>10}")
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0
        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_table_get() -> None:
            for key in probes:
                table.get(key)

        def probe_dict_get() -> None:
            for key in probes:
                etalon.get(key)

        def probe_table_put() -> None:
            for i, key in enumerate(probes):
                table.put(key, i)

        def probe_dict_put() -> None:
            for i, key in enumerate(probes):
                etalon[key] = i

        t_table_get = bench(probe_table_get) / N_PROBES * 1e6
        t_dict_get = bench(probe_dict_get) / N_PROBES * 1e6
        t_table_put = bench(probe_table_put) / N_PROBES * 1e6
        t_dict_put = bench(probe_dict_put) / N_PROBES * 1e6
        for key, value in (
            ("table_get", t_table_get), ("dict_get", t_dict_get),
            ("table_put", t_table_put), ("dict_put", t_dict_put),
        ):
            results[key]["alpha"].append(alpha)
            results[key]["time"].append(value)
        print(
            f"{alpha:>5} {n:>6} {t_table_get:>10.3f} {t_dict_get:>10.3f} "
            f"{t_table_put:>10.3f} {t_dict_put:>10.3f}"
        )

    out_dir = Path(__file__).resolve().parent
    fig, (ax_get, ax_put) = plt.subplots(1, 2, figsize=(13, 5))
    for ax, title, table_key, dict_key in (
        (ax_get, "get", "table_get", "dict_get"),
        (ax_put, "put (обновление)", "table_put", "dict_put"),
    ):
        ax.plot(results[table_key]["alpha"], results[table_key]["time"],
                marker="o", label="HashTable")
        ax.plot(results[dict_key]["alpha"], results[dict_key]["time"],
                marker="s", label="dict")
        ax.set_xlabel("коэффициент загрузки α")
        ax.set_ylabel("время, мкс/операция")
        ax.set_title(f"Среднее время {title} от α")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("HashTable с цепочками против встроенного dict")
    fig.tight_layout()
    fig.savefig(out_dir / "lab08-time-vs-alpha.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    chain_length_experiment(seed)
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
