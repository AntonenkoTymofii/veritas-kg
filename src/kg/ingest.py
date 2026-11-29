"""Етап ingest: data/raw -> data/chunks/<документ>.jsonl.

Кожен рядок JSONL — один фрагмент:
{chunk_id, file, title, course, page, page_end, n_words, text}
"""
import fnmatch
import json
from pathlib import Path

import yaml

from kg import config
from kg.chunking import chunk_paragraphs
from kg.readers import read_document
from kg.textnorm import word_count

SUPPORTED = {".pdf", ".docx", ".ipynb"}

_TRANSLIT = dict(zip(
    "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя'’",
    ["a", "b", "v", "h", "g", "d", "e", "ie", "zh", "z", "y", "i", "i", "i", "k", "l", "m",
     "n", "o", "p", "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "iu", "ia", "", ""],
))


def slugify(name: str, max_len: int = 40) -> str:
    """ASCII-ідентифікатор документа з імені файлу: «ПЗКС1_посібник» -> «pzks1-posibnyk»."""
    out = "".join(_TRANSLIT.get(ch, ch) for ch in name.lower())
    out = "".join(ch if ch.isascii() and ch.isalnum() else "-" for ch in out)
    out = "-".join(part for part in out.split("-") if part)
    return out[:max_len].rstrip("-")


def load_corpus_meta(path: Path = config.ROOT / "corpus.yaml") -> dict:
    """Читає corpus.yaml (курси і назви документів)."""
    if not path.exists():
        return {"courses": {}, "titles": {}}
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def course_for(filename: str, meta: dict) -> str | None:
    """Назва курсу для файлу за шаблонами з corpus.yaml."""
    for course in meta.get("courses", {}).values():
        if any(fnmatch.fnmatch(filename, pattern) for pattern in course["files"]):
            return course["name"]
    return None


def chunk_document(path: Path, meta: dict) -> list[dict]:
    """Читає документ і повертає його фрагменти у вигляді словників."""
    slug = slugify(path.stem)
    records = []
    for n, paras in enumerate(chunk_paragraphs(read_document(path)), start=1):
        text = "\n\n".join(p.text for p in paras)
        records.append({
            "chunk_id": f"{slug}-{n:03d}",
            "file": path.name,
            "title": meta.get("titles", {}).get(path.name, path.stem),
            "course": course_for(path.name, meta),
            "page": paras[0].page,
            "page_end": paras[-1].page,
            "n_words": word_count(text),
            "text": text,
        })
    return records


def write_jsonl(records: list[dict], out: Path) -> None:
    """Записує фрагменти у JSONL (UTF-8, кирилиця без екранування)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def ingest(raw_dir: Path = config.RAW, out_dir: Path = config.CHUNKS,
           only: str | None = None) -> dict[str, int]:
    """Обробляє всі (або один `only`) документи. Повертає {файл: кількість фрагментів}."""
    meta = load_corpus_meta()
    stats = {}
    for path in sorted(raw_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED or (only and path.name != only):
            continue
        records = chunk_document(path, meta)
        write_jsonl(records, out_dir / f"{slugify(path.stem)}.jsonl")
        stats[path.name] = len(records)
    return stats


def iter_chunks(chunks_dir: Path = config.CHUNKS):
    """Перебирає всі фрагменти з усіх JSONL-файлів."""
    for path in sorted(chunks_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
