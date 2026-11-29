"""Векторний пошук по фрагментах для базової лінії B (класичний RAG).

Проблема наївного варіанта: модель paraphrase-multilingual-MiniLM-L12-v2 читає лише перші
128 токенів, а фрагмент має 400–800 слів, тож решта тексту в ембединг не потрапляла.
Тут фрагмент ділиться на вікна (~120 слів із перекриттям), кожне вікно отримує ембединг,
а оцінка фрагмента — найкраще вікно. Модель і розмір вікна задаються параметрами, щоб
порівняти варіанти за recall@k на питаннях з eval/questions.yaml.
"""
from dataclasses import dataclass, field
from functools import lru_cache

from kg import config

# моделі e5 очікують префікси «query: » / «passage: »
PREFIXES = {"intfloat/multilingual-e5-large": ("query: ", "passage: ")}


def windows(text: str, size: int = 120, step: int = 90) -> list[str]:
    """Вікна по size слів із кроком step (перекриття size - step слів)."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - size + step, step)]


@dataclass
class ChunkIndex:
    """Індекс вікон фрагментів у пам'яті (79 фрагментів — база не потрібна)."""
    model: str
    size: int = 120
    chunk_ids: list[str] = field(default_factory=list)   # chunk_id для кожного вікна
    vectors: list[list[float]] = field(default_factory=list)

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """k найкращих фрагментів: (chunk_id, найкраща косинусна близькість серед його вікон)."""
        q_prefix = PREFIXES.get(self.model, ("", ""))[0]
        q = _model(self.model).embed([q_prefix + query])
        q = list(next(iter(q)))
        best: dict[str, float] = {}
        for cid, v in zip(self.chunk_ids, self.vectors):
            score = sum(a * b for a, b in zip(q, v))
            best[cid] = max(best.get(cid, -1.0), score)
        return sorted(best.items(), key=lambda x: -x[1])[:k]


@lru_cache
def _model(name: str):
    from fastembed import TextEmbedding
    return TextEmbedding(name, cache_dir=str(config.DATA / "models"))


@lru_cache
def build_index(model: str = "intfloat/multilingual-e5-large", size: int = 120) -> ChunkIndex:
    """Будує індекс з data/chunks (size=0 — цілий фрагмент одним вікном, як у графі)."""
    import hashlib
    import json
    from kg.ingest import iter_chunks
    p_prefix = PREFIXES.get(model, ("", ""))[1]
    index = ChunkIndex(model, size)
    texts = []
    for chunk in iter_chunks():
        parts = [chunk["text"]] if size == 0 else windows(chunk["text"], size, max(size * 3 // 4, 1))
        for part in parts:
            index.chunk_ids.append(chunk["chunk_id"])
            texts.append(p_prefix + part)
    # кеш на диску: ембединги e5-large на CPU рахуються хвилинами; ключ — модель + тексти вікон
    key = hashlib.sha1((model + "\n".join(texts)).encode()).hexdigest()[:12]
    cache = config.DATA / "models" / f"b_index_{key}.json"
    if cache.exists():
        index.vectors = json.loads(cache.read_text(encoding="utf-8"))
    else:
        index.vectors = [[round(float(x), 6) for x in v] for v in _model(model).embed(texts)]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(index.vectors), encoding="utf-8")
    return index


def recall_at_k(index: ChunkIndex, questions: list[dict], chunks: dict, ks=(5, 8, 10)) -> dict:
    """Частка питань, де серед k знайдених є хоча б одне / усі джерела."""
    from kg.evaluation import source_chunks
    rows = [(q, set(source_chunks(q, chunks))) for q in questions if q["type"] != "unanswerable"]
    rows = [(q, s) for q, s in rows if s]
    result = {}
    for k in ks:
        hits_any = hits_all = 0
        for q, src in rows:
            found = {cid for cid, _ in index.search(q["question"], k)}
            hits_any += bool(found & src)
            hits_all += src <= found
        result[k] = {"any": round(hits_any / len(rows), 3), "all": round(hits_all / len(rows), 3)}
    return result
