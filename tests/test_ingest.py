"""Тести етапу ingest: нормалізація тексту, читання PDF, фрагментація."""
import json

import pymupdf
import pytest

from kg.chunking import chunk_paragraphs, split_long
from kg.ingest import chunk_document, slugify
from kg.readers import Paragraph, paragraphs_from_ipynb, paragraphs_from_pdf
from kg.textnorm import clean_text, dehyphenate, fix_mixed_word, is_noise_line, normalize


# --- textnorm ---

def test_latin_i_in_ukrainian_word_is_fixed():
    assert normalize("Лiнiйна регресiя") == normalize("Лінійна регресія") == "лінійна регресія"


def test_pure_latin_words_untouched():
    assert fix_mixed_word("Python numpy") == "Python numpy"
    assert fix_mixed_word("SIMD-системах") == "SIMD-системах"


def test_dehyphenate_joins_line_break_but_keeps_compound():
    assert dehyphenate("кори-\nсним") == "корисним"
    assert dehyphenate("Тарасенко-\nКлятченко") == "Тарасенко-\nКлятченко"


def test_noise_lines_detected():
    assert is_noise_line("1 0 0 0 0 0 1 1 0 1 0 1 0 0")
    assert is_noise_line("К П І і м . І г о р я")
    assert is_noise_line("1 1 0")
    assert not is_noise_line("1")
    assert not is_noise_line("Лабораторна робота 1: Знайомство з Mininet")


def test_clean_text_removes_noise_and_spaces():
    assert clean_text("0 1 0 1 1 0 0 1\nПР 1:   Лінійна регресія") == "ПР 1: Лінійна регресія"


def test_slugify_cyrillic():
    assert slugify("ПЗКС1_посібник2020-виправ") == "pzks1-posibnyk2020-vyprav"
    assert slugify("Lab_1") == "lab-1"


# --- chunking ---

def words(n: int, word: str = "слово") -> str:
    return " ".join([word] * n)


def test_paragraphs_are_not_broken_and_sizes_in_range():
    paras = [Paragraph(i // 3 + 1, words(150) + ".") for i in range(20)]   # 3000 слів
    chunks = chunk_paragraphs(paras, 400, 800, 80)
    for ch in chunks:
        assert all(p in paras for p in ch)               # абзаци цілі
        assert sum(len(p.text.split()) for p in ch) <= 800
    assert sum(len(p.text.split()) for p in chunks[0]) >= 400


def test_overlap_repeats_last_paragraph():
    paras = [Paragraph(1, words(60, f"w{i}")) for i in range(30)]
    chunks = chunk_paragraphs(paras, 400, 800, 80)
    assert len(chunks) > 1
    assert chunks[1][0] is chunks[0][-1]                  # перекриття: 60 слів ≤ 80


def test_every_paragraph_is_covered():
    paras = [Paragraph(1, words(70, f"w{i}")) for i in range(25)]
    chunks = chunk_paragraphs(paras)
    covered = {id(p) for ch in chunks for p in ch}
    assert covered == {id(p) for p in paras}


def test_long_paragraph_split_by_sentences():
    par = Paragraph(5, " ".join([words(99) + "."] * 20))  # 2000 слів
    pieces = split_long(par, 800)
    assert len(pieces) == 3
    assert all(p.page == 5 and len(p.text.split()) <= 800 for p in pieces)


def test_small_document_is_one_chunk():
    assert len(chunk_paragraphs([Paragraph(1, words(50)), Paragraph(2, words(50))])) == 1


# --- readers ---

@pytest.fixture
def sample_pdf(tmp_path):
    """PDF із 3 сторінок, по два абзаци на кожній (вбудований шрифт без кирилиці)."""
    path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    for n in range(1, 4):
        page = doc.new_page()
        page.insert_text((72, 150), f"Page {n}. First paragraph about concept {n}.",
                         fontname="helv")
        page.insert_text((72, 300), f"Second paragraph of page {n}.", fontname="helv")
    doc.save(path)
    return path


def test_pdf_pages_and_paragraphs(sample_pdf):
    paras = paragraphs_from_pdf(sample_pdf)
    assert [p.page for p in paras] == [1, 1, 2, 2, 3, 3]


def test_chunk_document_metadata(sample_pdf):
    meta = {"courses": {"x": {"name": "Курс X", "files": ["sample*"]}}, "titles": {}}
    [rec] = chunk_document(sample_pdf, meta)
    assert rec["chunk_id"] == "sample-001"
    assert rec["course"] == "Курс X"
    assert (rec["page"], rec["page_end"]) == (1, 3)


def test_ipynb_cells_as_pages(tmp_path):
    nb = {"cells": [
        {"cell_type": "markdown", "source": ["<center>**Скаляр** &mdash; число</center>"]},
        {"cell_type": "code", "source": ["import numpy as np"]},
        {"cell_type": "markdown", "source": [""]},
    ]}
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps(nb), encoding="utf-8")
    paras = paragraphs_from_ipynb(path)
    assert [(p.page, p.text) for p in paras] == [(1, "**Скаляр** — число"), (2, "import numpy as np")]


def test_running_header_removed(tmp_path):
    path = tmp_path / "hdr.pdf"
    doc = pymupdf.open()
    for n in range(1, 6):
        page = doc.new_page()
        page.insert_text((72, 30), "Running Header", fontname="helv")
        page.insert_text((72, 300), f"Body text of page {n}.", fontname="helv")
        page.insert_text((300, 820), f"{n}", fontname="helv")
    doc.save(path)
    paras = paragraphs_from_pdf(path)
    assert [p.text for p in paras] == [f"Body text of page {n}." for n in range(1, 6)]
