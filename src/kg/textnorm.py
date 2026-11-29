"""Очищення і нормалізація тексту.

Текст фрагментів зберігається майже дослівно (щоб цитати-докази можна було
перевірити), а normalize() використовується лише для пошуку і злиття дублікатів.
"""
import re
import unicodedata

# Латинські літери, схожі на кириличні. У PDF курсу СШІ «і» набрано латинською «i».
_LATIN_TO_CYR = str.maketrans({"i": "і", "I": "І", "a": "а", "e": "е", "o": "о",
                               "c": "с", "p": "р", "x": "х", "y": "у"})
_CYR = re.compile(r"[а-яіїєґА-ЯІЇЄҐ]")
_LETTERS = re.compile(r"[^\W\d_]+")   # суцільна послідовність літер


def fix_mixed_word(word: str) -> str:
    """Замінює латинські двійники на кирилицю в тих частинах слова, де вже є кирилиця.

    «Лiнiйна» -> «Лінійна»; «SIMD-системах» лишається («SIMD» без кирилиці);
    «Python» і «numpy» не змінюються.
    """
    def fix(m: re.Match) -> str:
        part = m.group()
        return part.translate(_LATIN_TO_CYR) if _CYR.search(part) else part
    return _LETTERS.sub(fix, word)


def normalize(text: str) -> str:
    """Ключ для порівняння: NFC, кирилиця замість латинських двійників, нижній регістр,
    апострофи уніфіковані, зайві пробіли прибрані."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[’ʼ`']", "'", text)
    text = fix_mixed_word(text)
    return " ".join(text.lower().split())


def dehyphenate(text: str) -> str:
    """Склеює слова, розірвані переносом у кінці рядка: «кори-\\nсним» -> «корисним».

    Перенос перед великою літерою лишається (це складне слово: «Тарасенко-Клятченко»).
    """
    text = re.sub(r"(\w)-\s*\n\s*([a-zа-яіїєґ])", r"\1\2", text)
    return re.sub(r"(\w)- ([a-zа-яіїєґ])", r"\1\2", text)


def is_noise_line(line: str) -> bool:
    """Чи є рядок декоративним шумом титульної сторінки.

    Шум — це довгі послідовності «0 1 0 1 …» або розріджений текст «К П І і м . …»,
    де майже всі «слова» мають довжину 1.
    """
    tokens = line.split()
    if len(tokens) >= 2 and all(set(t) <= {"0", "1"} for t in tokens):
        return True          # «1 0 0 1», «00 1 0»
    if len(tokens) < 6:
        return False
    if sum(set(t) <= {"0", "1"} for t in tokens) / len(tokens) > 0.8:
        return True
    return sum(len(t) == 1 for t in tokens) / len(tokens) > 0.8


def clean_text(text: str) -> str:
    """Прибирає шумові рядки, переноси, керувальні символи і зайві пробіли."""
    text = unicodedata.normalize("NFC", text).replace("­", "")
    lines = [ln for ln in text.splitlines() if not is_noise_line(ln)]
    text = dehyphenate("\n".join(lines))
    text = re.sub(r"[ \t ]+", " ", text)
    return " ".join(text.split())


def word_count(text: str) -> int:
    """Кількість слів (послідовностей без пробілів)."""
    return len(text.split())
