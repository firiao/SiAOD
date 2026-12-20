"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура.

Запуск: python lab07-substring-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию.

    Сложность: O(n·m) в худшем случае, O(n) в среднем; память O(1).
    """
    if not pattern:
        return [], 0
    n = len(text)
    m = len(pattern)
    occurrences: list[int] = []
    comparisons = 0
    for start in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[start + j] != pattern[j]:
                break
            j += 1
        if j == m:
            occurrences.append(start)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Сложность построения: O(m) времени и O(m) памяти.
    """
    pi = [0] * len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта.

    Сложность: O(n + m) времени, O(m) памяти; перекрывающиеся вхождения
    находятся за счёт перехода j = pi[j - 1] после каждого совпадения.
    """
    if not pattern:
        return [], 0
    m = len(pattern)
    pi = prefix_function(pattern)
    occurrences: list[int] = []
    comparisons = 0
    j = 0
    for i, ch in enumerate(text):
        while True:
            comparisons += 1
            if ch == pattern[j]:
                j += 1
                break
            if j == 0:
                break
            j = pi[j - 1]
        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1]
    return occurrences, comparisons


def rabin_karp_search(text: str, pattern: str,
                      base: int = 256, mod: int = 1_000_000_007) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Средняя сложность: O(n + m); худший случай O(n·m) при массовых
    коллизиях хешей, поэтому при равенстве хешей обязательна посимвольная
    проверка окна. Память O(1).
    """
    if not pattern:
        return [], 0
    n = len(text)
    m = len(pattern)
    if m > n:
        return [], 0
    high_power = pow(base, m - 1, mod)
    pattern_hash = 0
    for ch in pattern:
        pattern_hash = (pattern_hash * base + ord(ch)) % mod
    window_hash = 0
    for i in range(m):
        window_hash = (window_hash * base + ord(text[i])) % mod
    occurrences: list[int] = []
    comparisons = 0
    for start in range(n - m + 1):
        if window_hash == pattern_hash:
            j = 0
            while j < m:
                comparisons += 1
                if text[start + j] != pattern[j]:
                    break
                j += 1
            if j == m:
                occurrences.append(start)
        if start < n - m:
            window_hash = (
                (window_hash - ord(text[start]) * high_power) * base
                + ord(text[start + m])
            ) % mod
    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern.
    """
    table: dict[str, int] = {}
    for i, ch in enumerate(pattern):
        table[ch] = i
    return table


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица хорошего суффикса: shift[k] — минимальный безопасный сдвиг
    при уже совпавшем суффиксе шаблона длины k (k = 0..m).
    """
    m = len(pattern)
    shifts = [1] * (m + 1)
    for k in range(1, m + 1):
        for shift in range(1, m + 1):
            start = max(shift, m - k)
            if all(pattern[t] == pattern[t - shift] for t in range(start, m)):
                shifts[k] = shift
                break
    return shifts


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение с конца шаблона, сдвиг по максимуму
    эвристик плохого символа и хорошего суффикса (сдвиг всегда не меньше 1).

    Средняя сложность: O(n / m) при большом алфавите; худший случай O(n·m).
    """
    if not pattern:
        return [], 0
    n = len(text)
    m = len(pattern)
    if m > n:
        return [], 0
    bad = bad_char_table(pattern)
    good = good_suffix_table(pattern)
    occurrences: list[int] = []
    comparisons = 0
    pos = 0
    while pos <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if text[pos + j] != pattern[j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(pos)
            pos += good[m]
        else:
            bad_shift = j - bad.get(text[pos + j], -1)
            if bad_shift < 1:
                bad_shift = 1
            good_shift = good[m - 1 - j]
            pos += max(bad_shift, good_shift)
    return occurrences, comparisons


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check() -> None:
    """Граничные и типовые случаи + сверка всех алгоритмов с эталоном."""
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []

    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
    assert prefix_function("") == []
    assert prefix_function("a") == [0]
    assert prefix_function("aaaa") == [0, 1, 2, 3]

    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    for search in algorithms:
        name = search.__name__
        occ, _ = search("aaaa", "aa")
        assert occ == [0, 1, 2], f"{name}: перекрывающиеся вхождения теряются"
        occ, _ = search("abc", "abc")
        assert occ == [0], f"{name}: шаблон, равный тексту"
        occ, _ = search("abc", "abcd")
        assert occ == [], f"{name}: шаблон длиннее текста"
        occ, _ = search("", "a")
        assert occ == [], f"{name}: пустой текст"
        occ, _ = search("abc", "")
        assert occ == [], f"{name}: пустой шаблон"
        occ, _ = search("абаба", "аба")
        assert occ == [0, 2], f"{name}: юникод и перекрытия"

    rng = random.Random(0)
    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 60)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, (
                f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
            assert comparisons >= 0

    collision_occ, collision_cmp = rabin_karp_search("abababab", "aba", base=1, mod=2)
    assert collision_occ == [0, 2, 4] and collision_cmp > 0
    for search in algorithms:
        for text in ("abcabcabc", "mississippi", "x" * 50, "ab" * 40):
            for pattern in ("abc", "issi", "xx", "bab", "a", text[:5]):
                occ, _ = search(text, pattern)
                assert occ == reference_occurrences(text, pattern), (
                    f"{search.__name__}: {text!r}, {pattern!r}"
                )
    print("self_check: OK")


TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5

LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def make_plots(results: dict) -> None:
    """Графики сравнений и времени от длины шаблона для двух типов текстов."""
    out_dir = Path(__file__).resolve().parent
    file_names = {
        "малый алфавит (ab)": "lab07-small-alphabet.png",
        "естественно-подобный": "lab07-natural.png",
    }
    markers = {
        "наивный": "o",
        "КМП": "s",
        "Рабин–Карп": "^",
        "Бойер–Мур": "D",
    }
    for text_name, by_len in results.items():
        fig, (ax_cmp, ax_time) = plt.subplots(1, 2, figsize=(13, 5))
        for algo in markers:
            lengths = sorted(by_len)
            cmps = [by_len[m][algo][1] for m in lengths]
            times = [by_len[m][algo][2] for m in lengths]
            ax_cmp.loglog(
                lengths, cmps, marker=markers[algo], label=algo
            )
            ax_time.loglog(
                lengths, times, marker=markers[algo], label=algo
            )
        ax_cmp.set_xlabel("длина шаблона |P|")
        ax_cmp.set_ylabel("сравнений символов")
        ax_cmp.set_title("Сравнения символов")
        ax_time.set_xlabel("длина шаблона |P|")
        ax_time.set_ylabel("время, с")
        ax_time.set_title("Время поиска")
        for ax in (ax_cmp, ax_time):
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"Поиск подстроки: {text_name}, |T| = {TEXT_SIZE}")
        fig.tight_layout()
        fig.savefig(out_dir / file_names.get(text_name, "lab07.png"), dpi=150)
        plt.close(fig)


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    algorithms = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("Бойер–Мур", boyer_moore_search),
    ]
    results: dict = {}
    for text_name, text in texts.items():
        results[text_name] = {}
        for m in PATTERN_LENGTHS:
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            results[text_name][m] = {}
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                t = bench(search, sample, pattern)
                results[text_name][m][name] = (len(occurrences), comparisons, t)
                print(
                    f"  {name:<12} вхождений = {len(occurrences):>5}  "
                    f"сравнений = {comparisons:>10}  t = {t:.6f} c"
                )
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
