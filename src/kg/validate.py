"""Етап validate: перевірка файлів data/extracted/*.json.

Перевіряється: схема (pydantic з онтології), відповідність chunk_id імені
файлу і наявність фрагмента, а також те, що КОЖНА цитата evidence дослівно
є в тексті фрагмента (найпростіший детектор галюцинацій).
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from kg import config
from kg.ingest import iter_chunks
from kg.schema import extraction_model

_QUOTES = str.maketrans({"’": "'", "ʼ": "'", "`": "'", "“": '"', "”": '"', "«": '"', "»": '"',
                         "–": "-", "—": "-"})


def _squash(text: str) -> str:
    """Текст для порівняння цитат: однакові лапки/тире, без різниці в пробілах."""
    return " ".join(text.translate(_QUOTES).split())


def evidence_in_text(evidence: str, text: str) -> bool:
    """Чи трапляється цитата в тексті фрагмента дослівно (з точністю до пробілів і лапок)."""
    return _squash(evidence) in _squash(text)


@dataclass
class Result:
    """Результат перевірки одного файлу."""
    path: Path
    errors: list[str] = field(default_factory=list)
    extraction: object = None

    @property
    def ok(self) -> bool:
        return not self.errors


def chunk_texts(chunks_dir: Path = config.CHUNKS) -> dict[str, str]:
    """{chunk_id: текст} для всіх фрагментів."""
    return {c["chunk_id"]: c["text"] for c in iter_chunks(chunks_dir)}


def _format_pydantic(err: ValidationError) -> list[str]:
    """Коротко і зрозуміло: де помилка і що не так."""
    out = []
    for e in err.errors():
        where = ".".join(str(p) for p in e["loc"])
        out.append(f"{where}: {re.sub(r'^Value error, ', '', e['msg'])}")
    return out


def validate_file(path: Path, texts: dict[str, str]) -> Result:
    """Перевіряє один файл витягування."""
    result = Result(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ext = extraction_model().model_validate(data)
    except json.JSONDecodeError as e:
        result.errors.append(f"не JSON: {e}")
        return result
    except ValidationError as e:
        result.errors.extend(_format_pydantic(e))
        return result
    if ext.chunk_id != path.stem:
        result.errors.append(f"chunk_id «{ext.chunk_id}» не збігається з іменем файлу")
    text = texts.get(ext.chunk_id)
    if text is None:
        result.errors.append(f"фрагмента {ext.chunk_id} немає в data/chunks")
        return result
    for item in [*ext.entities, *ext.relations]:
        if not evidence_in_text(item.evidence, text):
            label = getattr(item, "name", None) or f"{item.type} {item.source.name} -> {item.target.name}"
            result.errors.append(f"evidence не знайдено в тексті ({label}): «{item.evidence[:80]}»")
    result.extraction = ext
    return result


def validate_all(extracted_dir: Path = config.EXTRACTED, only: list[str] | None = None) -> list[Result]:
    """Перевіряє всі (або вибрані за chunk_id) файли витягування."""
    texts = chunk_texts()
    paths = sorted(extracted_dir.glob("*.json"))
    if only:
        paths = [p for p in paths if p.stem in set(only)]
    return [validate_file(p, texts) for p in paths]
