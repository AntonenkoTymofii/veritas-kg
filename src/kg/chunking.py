"""Об'єднання абзаців у фрагменти по 400–800 слів з перекриттям.

Абзаци не розриваються. Виняток — абзац, довший за MAX_WORDS: його ділимо
за реченнями, бо інакше фрагмент вийде завеликим.
"""
import re

from kg import config
from kg.readers import Paragraph
from kg.textnorm import word_count

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_long(par: Paragraph, max_words: int) -> list[Paragraph]:
    """Ділить надто довгий абзац на шматки з цілих речень."""
    if word_count(par.text) <= max_words:
        return [par]
    pieces, current = [], []
    for sentence in _SENTENCE_SPLIT.split(par.text):
        if current and word_count(" ".join(current + [sentence])) > max_words:
            pieces.append(Paragraph(par.page, " ".join(current)))
            current = []
        current.append(sentence)
    if current:
        pieces.append(Paragraph(par.page, " ".join(current)))
    return pieces


def _overlap_tail(paras: list[Paragraph], overlap_words: int) -> list[Paragraph]:
    """Останні абзаци фрагмента, що разом мають не більше overlap_words слів."""
    tail, total = [], 0
    for par in reversed(paras):
        total += word_count(par.text)
        if total > overlap_words:
            break
        tail.insert(0, par)
    return tail


def chunk_paragraphs(paras: list[Paragraph], min_words: int = config.MIN_WORDS,
                     max_words: int = config.MAX_WORDS,
                     overlap_words: int = config.OVERLAP_WORDS) -> list[list[Paragraph]]:
    """Групує абзаци у фрагменти. Повертає список фрагментів (кожен — список абзаців)."""
    units = [piece for par in paras for piece in split_long(par, max_words)]
    chunks: list[list[Paragraph]] = []
    current: list[Paragraph] = []
    fresh = 0  # скільки абзаців у current не є перекриттям з попереднім фрагментом
    for par in units:
        size = sum(word_count(p.text) for p in current)
        if fresh and size + word_count(par.text) > max_words and size >= min_words:
            chunks.append(current)
            current = _overlap_tail(current, overlap_words)
            fresh = 0
        current.append(par)
        fresh += 1
    if fresh:
        chunks.append(current)
    return _merge_small_tail(chunks, min_words, max_words)


def _merge_small_tail(chunks: list[list[Paragraph]], min_words: int,
                      max_words: int) -> list[list[Paragraph]]:
    """Короткий останній фрагмент приєднуємо до попереднього, якщо вміщається."""
    if len(chunks) < 2:
        return chunks
    last = chunks[-1]
    prev_ids = {id(p) for p in chunks[-2]}
    new_part = [p for p in last if id(p) not in prev_ids]
    words = lambda ps: sum(word_count(p.text) for p in ps)
    if words(new_part) < min_words // 2 and words(chunks[-2]) + words(new_part) <= max_words * 1.25:
        chunks[-2] = chunks[-2] + new_part
        chunks.pop()
    return chunks
