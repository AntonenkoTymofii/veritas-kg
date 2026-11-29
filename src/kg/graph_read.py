"""Запити до графа ЛИШЕ на читання (використовуються MCP-сервером і оцінюванням).

Усі транзакції відкриваються в режимі READ: Neo4j відхилить будь-який запис.
Кожна відповідь містить chunk_id джерел, щоб твердження можна було перевірити.
"""
from neo4j import READ_ACCESS

from kg.embed import embed
from kg.textnorm import normalize

ENTITY_LABELS = ["Course", "Topic", "Concept", "Lab", "Tool"]


def _read(driver, query: str, **params) -> list[dict]:
    """Виконує запит у read-транзакції і повертає список словників."""
    with driver.session(default_access_mode=READ_ACCESS) as session:
        return session.execute_read(lambda tx: [r.data() for r in tx.run(query, **params)])


_SOURCES = """
    [(n)-[m:MENTIONED_IN]->(c:Chunk) |
        {chunk_id: c.chunk_id, file: c.file, page: c.page, evidence: m.evidence}] AS sources"""


def search_concepts(driver, query: str, k: int = 5) -> list[dict]:
    """Векторний пошук понять + точний/частковий збіг назви для Lab, Tool, Topic, Course."""
    k = max(1, min(int(k), 20))
    vector_hits = _read(driver, f"""
        CALL db.index.vector.queryNodes('concept_embedding', $k, $vector) YIELD node AS n, score
        RETURN labels(n)[0] AS type, n.name AS name, n.definition AS definition,
               round(score, 3) AS score, {_SOURCES}
        """, k=k, vector=embed([query])[0])
    name_hits = _read(driver, f"""
        MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) AND n.key CONTAINS $q
        RETURN labels(n)[0] AS type, n.name AS name, n.definition AS definition,
               1.0 AS score, {_SOURCES}
        ORDER BY n.key = $q DESC, size(n.key) ASC
        LIMIT $k""", labels=ENTITY_LABELS, q=normalize(query), k=k)
    seen, result = set(), []
    for hit in name_hits + vector_hits:
        if (hit["type"], hit["name"]) not in seen:
            seen.add((hit["type"], hit["name"]))
            result.append(hit)
    return result[:k]


def find_node(driver, name: str) -> dict | None:
    """Вузол за назвою: спершу точний збіг ключа, потім частковий."""
    rows = _read(driver, """
        MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels)
          AND (n.key = $key OR n.key CONTAINS $key)
        RETURN elementId(n) AS id, labels(n)[0] AS type, n.name AS name, n.key = $key AS exact
        ORDER BY exact DESC, size(n.key) ASC LIMIT 1""", labels=ENTITY_LABELS, key=normalize(name))
    return rows[0] if rows else None


def get_neighbors(driver, name: str, depth: int = 1) -> dict:
    """Підграф навколо вузла (глибина 1–2) без вузлів-фрагментів.

    Для кожного зв'язку повертаються chunk_ids і цитати-докази.
    """
    depth = 2 if int(depth) >= 2 else 1
    node = find_node(driver, name)
    if not node:
        return {"found": False, "query": name, "nodes": [], "relations": []}
    rels = _read(driver, f"""
        MATCH (start) WHERE elementId(start) = $id
        MATCH p = (start)-[*1..{depth}]-(other)
        WHERE none(x IN nodes(p) WHERE x:Chunk)
        UNWIND relationships(p) AS r
        WITH DISTINCT r
        RETURN type(r) AS type, startNode(r).name AS source, labels(startNode(r))[0] AS source_type,
               endNode(r).name AS target, labels(endNode(r))[0] AS target_type,
               r.chunk_ids AS chunk_ids, r.evidence AS evidence, r.derived_from AS derived_from
        LIMIT 200""", id=node["id"])
    nodes = _read(driver, f"""
        MATCH (start) WHERE elementId(start) = $id
        MATCH p = (start)-[*0..{depth}]-(n)
        WHERE none(x IN nodes(p) WHERE x:Chunk)
        WITH DISTINCT n
        RETURN labels(n)[0] AS type, n.name AS name, n.definition AS definition,
               [(n)-[:MENTIONED_IN]->(c:Chunk) | c.chunk_id] AS chunk_ids
        LIMIT 100""", id=node["id"])
    return {"found": True, "center": {"type": node["type"], "name": node["name"]},
            "nodes": nodes, "relations": rels}


def get_source(driver, chunk_id: str) -> dict:
    """Текст фрагмента з файлом, сторінками і курсом."""
    rows = _read(driver, """
        MATCH (c:Chunk {chunk_id: $id})
        RETURN c.chunk_id AS chunk_id, c.file AS file, c.title AS title, c.course AS course,
               c.page AS page, c.page_end AS page_end, c.text AS text""", id=chunk_id)
    return rows[0] if rows else {"chunk_id": chunk_id, "error": "фрагмент не знайдено"}


def search_chunks(driver, query: str, k: int = 5) -> list[dict]:
    """Векторний пошук по фрагментах (для класичного RAG у порівнянні)."""
    return _read(driver, """
        CALL db.index.vector.queryNodes('chunk_embedding', $k, $vector) YIELD node AS c, score
        RETURN c.chunk_id AS chunk_id, c.file AS file, c.page AS page, c.page_end AS page_end,
               round(score, 3) AS score, c.text AS text""", k=int(k), vector=embed([query])[0])
