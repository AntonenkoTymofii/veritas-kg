"""Читання документів у список абзаців із номерами сторінок.

Підтримуються PDF, DOCX (через конвертацію в PDF у Word) і Jupyter-ноутбуки.
"""
import html
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from kg import config
from kg.textnorm import clean_text, is_noise_line

SENTENCE_END = (".", "!", "?", ":", ";", "»", "”", ")")
PAGE_NUMBER = re.compile(r"^\s*\d+(\s*/\s*\d+)?\s*$")   # «7», «7 / 22»


@dataclass
class Paragraph:
    """Абзац тексту і сторінка (для ноутбука — номер комірки), де він починається."""
    page: int
    text: str


def _page_lines(page) -> list[dict]:
    """Рядки сторінки з координатами: text, x0, y0, x1, y1."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if not text or PAGE_NUMBER.match(text) or is_noise_line(text):
                continue
            x0, y0, x1, y1 = line["bbox"]
            lines.append({"text": text, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    return lines


def _gap_threshold(lines: list[dict]) -> float:
    """Поріг вертикального проміжку між абзацами для сторінки.

    Береться типовий (медіанний) проміжок між рядками: усе, що помітно більше
    за нього, вважається межею абзацу. Так працює і з одинарним, і з полуторним
    міжрядковим інтервалом.
    """
    gaps = [b["y0"] - a["y1"] for a, b in zip(lines, lines[1:]) if b["y0"] > a["y0"]]
    height = statistics.median(ln["y1"] - ln["y0"] for ln in lines)
    positive = [g for g in gaps if g > 0]
    # Якщо проміжків мало, «типовий» може виявитися якраз проміжком між абзацами
    typical = statistics.median(positive) if len(positive) >= 3 else 0.0
    return max(1.5 * typical, typical + 0.25 * height, 0.3 * height)


def _is_new_paragraph(prev: dict, line: dict, gap_threshold: float, text_width: float) -> bool:
    """Чи починається з рядка `line` новий абзац.

    Ознаки: проміжок більший за поріг, повернення вгору (нова колонка),
    або попередній рядок короткий і закінчується розділовим знаком.
    """
    gap = line["y0"] - prev["y1"]
    if gap > gap_threshold or line["y0"] < prev["y0"] - 1:
        return True
    prev_short = (prev["x1"] - prev["x0"]) < 0.8 * text_width
    return prev_short and prev["text"].endswith(SENTENCE_END)


def _margin_key(text: str) -> str:
    """Ключ рядка для пошуку колонтитулів: без цифр (номери сторінок різні)."""
    return re.sub(r"\d+", "#", text).strip().lower()


def find_running_headers(pages: list[tuple[list[dict], float]], margin: float = 0.1) -> set[str]:
    """Колонтитули: рядки у верхніх/нижніх 10% сторінки, що повторюються
    щонайменше на 3 сторінках і на 30% сторінок документа."""
    counts: dict[str, int] = {}
    for lines, height in pages:
        keys = {_margin_key(ln["text"]) for ln in lines
                if ln["y0"] < margin * height or ln["y1"] > (1 - margin) * height}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    limit = max(3, 0.3 * len(pages))
    return {key for key, n in counts.items() if n >= limit}


OCR_MAX_WORDS = 40        # OCR лише для «слайдових» сторінок із майже порожнім текстовим шаром
OCR_MIN_IMAGE_SHARE = 0.12  # і лише великих зображень (частка площі сторінки)


def _tessdata() -> str | None:
    """Папка з мовними моделями Tesseract (ukr, eng) або None, якщо OCR недоступний."""
    import os
    path = os.environ.get("TESSDATA_PREFIX") or str(config.TESSDATA)
    return path if Path(path, "ukr.traineddata").exists() else None


def ocr_page_images(page) -> list[str]:
    """Текст із великих зображень на сторінці, де майже немає звичайного тексту.

    Слайди часто містять таблиці й схеми картинкою (напр. шкала оцінок). Сторінки з
    достатнім текстом (методички зі скриншотами терміналу) не чіпаємо, щоб не тягнути шум."""
    tessdata = _tessdata()
    if not tessdata or len(page.get_text().split()) >= OCR_MAX_WORDS:
        return []
    area = page.rect.width * page.rect.height
    texts = []
    for img in page.get_images(full=True):
        for rect in page.get_image_rects(img[0]):
            if rect.width * rect.height < OCR_MIN_IMAGE_SHARE * area:
                continue
            pix = page.get_pixmap(clip=rect, dpi=200)
            with pymupdf.open("pdf", pix.pdfocr_tobytes(language="ukr+eng", tessdata=tessdata)) as ocr:
                text = clean_text(" ".join(p.get_text() for p in ocr))
            if len(text.split()) >= 5:
                texts.append(text)
    return texts


def paragraphs_from_pdf(path: Path, ocr: bool = True) -> list[Paragraph]:
    """Розбиває PDF на абзаци, зберігаючи номер сторінки (з 1). Колонтитули прибираються.

    Текст зі зображень на «слайдових» сторінках додається через OCR (див. ocr_page_images)."""
    result = []
    with pymupdf.open(path) as doc:
        pages = [(_page_lines(page), page.rect.height) for page in doc]
        headers = find_running_headers(pages)
        ocr_texts = {n: ocr_page_images(page) for n, page in enumerate(doc, start=1)} if ocr else {}
        for page_no, (lines, _) in enumerate(pages, start=1):
            lines = [ln for ln in lines if _margin_key(ln["text"]) not in headers]
            result += _page_paragraphs(page_no, lines)
            result += [Paragraph(page_no, t) for t in ocr_texts.get(page_no, [])]
    cleaned = [Paragraph(p.page, clean_text(p.text)) for p in result]
    return [p for p in cleaned if not _is_junk(p.text)]


def _page_paragraphs(page_no: int, lines: list[dict]) -> list[Paragraph]:
    """Рядки однієї сторінки → абзаци (за вертикальними проміжками і відступами)."""
    if not lines:
        return []
    threshold = _gap_threshold(lines)
    text_width = max(ln["x1"] for ln in lines) - min(ln["x0"] for ln in lines)
    result, current = [], [lines[0]["text"]]
    for prev, line in zip(lines, lines[1:]):
        if _is_new_paragraph(prev, line, threshold, text_width):
            result.append(Paragraph(page_no, "\n".join(current)))
            current = []
        current.append(line["text"])
    result.append(Paragraph(page_no, "\n".join(current)))
    return result


def _is_junk(text: str) -> bool:
    """Порожній абзац або розріджений декоративний текст («І г о р я С і к о»)."""
    tokens = text.split()
    return not tokens or all(len(t) <= 1 for t in tokens)


def docx_to_pdf(path: Path, out_dir: Path = config.CONVERTED) -> Path:
    """Конвертує DOCX у PDF через Microsoft Word (лише Windows). Результат кешується."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (path.stem + ".pdf")
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    import win32com.client  # імпорт тут: потрібен лише для DOCX
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    try:
        doc = word.Documents.Open(str(path.resolve()), ReadOnly=True)
        doc.ExportAsFixedFormat(str(out.resolve()), 17)  # 17 = PDF
        doc.Close(False)
    finally:
        word.Quit()
    return out


def _strip_markup(text: str) -> str:
    """Прибирає HTML-теги і сутності з markdown-комірки ноутбука."""
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text)


def paragraphs_from_ipynb(path: Path) -> list[Paragraph]:
    """Кожна комірка ноутбука — окремий абзац; «сторінка» = номер комірки (з 1)."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for i, cell in enumerate(nb["cells"], start=1):
        source = "".join(cell.get("source", []))
        if cell["cell_type"] == "markdown":
            source = _strip_markup(source)
        text = " ".join(source.split())
        if text:
            result.append(Paragraph(i, text))
    return result


def read_document(path: Path) -> list[Paragraph]:
    """Обирає читача за розширенням файлу."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return paragraphs_from_pdf(path)
    if suffix == ".docx":
        return paragraphs_from_pdf(docx_to_pdf(path))
    if suffix == ".ipynb":
        return paragraphs_from_ipynb(path)
    raise ValueError(f"Непідтримуваний формат: {path.name}")
