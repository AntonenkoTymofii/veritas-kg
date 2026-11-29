"""Векторні представлення (ембединги) тексту локальною багатомовною моделлю.

Модель paraphrase-multilingual-MiniLM-L12-v2 (384 виміри) працює без GPU і
без API-ключа та добре зіставляє українські й англійські терміни.
"""
from functools import lru_cache

from kg import config

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSIONS = 384


@lru_cache
def _model():
    from fastembed import TextEmbedding  # повільний імпорт: лише коли потрібно
    return TextEmbedding(MODEL_NAME, cache_dir=str(config.DATA / "models"))


def embed(texts: list[str]) -> list[list[float]]:
    """Ембединги для списку текстів (нормовані, для косинусної подібності)."""
    if not texts:
        return []
    vectors = []
    for v in _model().embed(texts, batch_size=32):
        norm = float((v ** 2).sum()) ** 0.5 or 1.0
        vectors.append([float(x) / norm for x in v])
    return vectors
