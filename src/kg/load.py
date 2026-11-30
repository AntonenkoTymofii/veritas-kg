"""Етап load: ідемпотентне завантаження фрагментів і витягувань у Neo4j.

Це ЄДИНЕ місце, яке пише в базу. Повторний запуск не створює дублікатів:
вузли зливаються за ключем (нормалізована назва), зв'язки — через MERGE.
Перед повторним завантаженням фрагмента його старі сліди (MENTIONED_IN і
посилання в зв'язках) знімаються, тож граф точно відповідає файлам.
"""
import json
from pathlib import Path

import yaml

from kg import config
from kg.embed import DIMENSIONS, embed
from kg.ingest import iter_chunks, load_corpus_meta
from kg.schema import extractable_types, load_ontology, relation_types
from kg.textnorm import normalize
from kg.validate import validate_all

ALIASES = config.DATA / "aliases.yaml"
LOAD_LOG = config.DATA / "load_log.jsonl"


# ---------- схема бази ----------

def ensure_schema(session) -> None:
    """Обмеження унікальності для кожного типу вузла і векторні індекси."""
    onto = load_ontology()
    for label in extractable_types(onto):
        session.run(f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
                    f"FOR (n:{label}) REQUIRE n.key IS UNIQUE")
    session.run("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE")
    for name, label in [("concept_embedding", "Concept"), ("chunk_embedding", "Chunk")]:
        session.run(
            f"CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON n.embedding "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {DIMENSIONS}, "
            f"`vector.similarity_function`: 'cosine'}}}}")


# ---------- злиття дублікатів (aliases.yaml, лише approved) ----------

def load_aliases(path: Path = ALIASES) -> dict[tuple[str, str], str]:
    """{(тип, нормалізований синонім): канонічна назва} для записів зі статусом approved."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    mapping = {}
    for item in data:
        if item.get("status") != "approved":
            continue
        for alias in item.get("aliases", []):
            mapping[(item["type"], normalize(alias))] = item["canonical"]
    return {key: _final_name(key[0], name, mapping) for key, name in mapping.items()}


def _final_name(type_: str, name: str, mapping: dict) -> str:
    """Іде ланцюжком синонімів до кінця: A → B, B → C дає A → C (цикл зупиняється)."""
    seen = set()
    while (type_, normalize(name)) in mapping and normalize(name) not in seen:
        seen.add(normalize(name))
        nxt = mapping[(type_, normalize(name))]
        if normalize(nxt) == normalize(name):
            break
        name = nxt
    return name


def canonical(type_: str, name: str, aliases: dict) -> tuple[str, str]:
    """(ключ, назва) вузла з урахуванням затверджених синонімів."""
    name = aliases.get((type_, normalize(name)), name)
    return normalize(name), name


# ---------- фрагменти і курси ----------

def load_chunks(session, chunks: list[dict]) -> None:
    """MERGE вузлів Chunk і Course (курс береться з corpus.yaml, а не з тексту)."""
    meta = load_corpus_meta()
    short = {c["name"]: c.get("short_name") for c in meta.get("courses", {}).values()}
    session.run("""
        UNWIND $rows AS row
        MERGE (c:Chunk {chunk_id: row.chunk_id})
        SET c.file = row.file, c.title = row.title, c.course = row.course,
            c.page = row.page, c.page_end = row.page_end, c.text = row.text
        WITH c, row WHERE row.course IS NOT NULL
        MERGE (co:Course {key: row.course_key})
        ON CREATE SET co.name = row.course, co.short_name = row.short_name,
                      co.source = 'corpus.yaml'
        """, rows=[{**c, "course_key": normalize(c["course"]) if c["course"] else None,
                    "short_name": short.get(c["course"])} for c in chunks])


def clear_chunk(session, chunk_id: str) -> None:
    """Знімає з графа все, що раніше було завантажено з цього фрагмента."""
    session.run("MATCH (:Chunk {chunk_id: $id})<-[m:MENTIONED_IN]-() DELETE m", id=chunk_id)
    session.run("""
        MATCH ()-[r]->() WHERE $id IN coalesce(r.chunk_ids, [])
        WITH r, [i IN range(0, size(r.chunk_ids) - 1) WHERE r.chunk_ids[i] <> $id] AS keep
        SET r.chunk_ids = [i IN keep | r.chunk_ids[i]], r.evidence = [i IN keep | r.evidence[i]]
        WITH r WHERE size(r.chunk_ids) = 0
        DELETE r""", id=chunk_id)


def delete_orphans(session) -> int:
    """Видаляє вузли, які більше не згадані в жодному фрагменті (крім курсів із corpus.yaml).

    Викликається наприкінці load, щоб повторне завантаження не перестворювало вузли.
    """
    return session.run("""
        MATCH (n) WHERE NOT n:Chunk AND NOT (n)-[:MENTIONED_IN]->() AND n.source IS NULL
        DETACH DELETE n RETURN count(*) AS c""").single()["c"]


# ---------- витягування ----------

def load_extraction(session, ext, course: str | None, aliases: dict) -> None:
    """Завантажує одне перевірене витягування (об'єкт Extraction)."""
    onto = load_ontology()
    clear_chunk(session, ext.chunk_id)
    for ent in ext.entities:
        key, name = canonical(ent.type, ent.name, aliases)
        props = {p: ent.props.get(p) for p in onto["nodes"][ent.type]["props"] if p != "name"}
        sets = "".join(f", n.{p} = coalesce(n.{p}, $props.{p})" for p in props)
        session.run(f"""
            MERGE (n:{ent.type} {{key: $key}})
            ON CREATE SET n.name = $name
            SET n.surface_forms = CASE WHEN $surface IN coalesce(n.surface_forms, [])
                    THEN n.surface_forms ELSE coalesce(n.surface_forms, []) + $surface END{sets}
            WITH n
            MATCH (c:Chunk {{chunk_id: $chunk_id}})
            MERGE (n)-[m:MENTIONED_IN]->(c)
            SET m.evidence = $evidence""",
            key=key, name=name, surface=ent.name, props=props,
            chunk_id=ext.chunk_id, evidence=ent.evidence)
        _link_course(session, ent.type, key, course, ext.chunk_id)
    for rel in ext.relations:
        assert rel.type in relation_types(onto)
        src_key, _ = canonical(rel.source.type, rel.source.name, aliases)
        dst_key, _ = canonical(rel.target.type, rel.target.name, aliases)
        session.run(f"""
            MATCH (a:{rel.source.type} {{key: $src}}), (b:{rel.target.type} {{key: $dst}})
            MERGE (a)-[r:{rel.type}]->(b)
            SET r.chunk_ids = coalesce(r.chunk_ids, []) + $chunk_id,
                r.evidence = coalesce(r.evidence, []) + $evidence""",
            src=src_key, dst=dst_key, chunk_id=ext.chunk_id, evidence=rel.evidence)


def _link_course(session, type_: str, key: str, course: str | None, chunk_id: str) -> None:
    """Lab і Topic фрагмента прив'язуються до курсу документа (з corpus.yaml).

    Такий зв'язок позначено derived_from = 'corpus.yaml', бо його джерело —
    метадані, а не цитата з тексту.
    """
    rel = {"Lab": "HAS_LAB", "Topic": "CONTAINS"}.get(type_)
    if not rel or not course:
        return
    session.run(f"""
        MATCH (co:Course {{key: $course}}), (n:{type_} {{key: $key}})
        MERGE (co)-[r:{rel}]->(n)
        ON CREATE SET r.derived_from = 'corpus.yaml', r.chunk_ids = [], r.evidence = []
        WITH r WHERE NOT $chunk_id IN r.chunk_ids
        SET r.chunk_ids = r.chunk_ids + $chunk_id, r.evidence = r.evidence + '[corpus.yaml]'""",
        course=normalize(course), key=key, chunk_id=chunk_id)


# ---------- ембединги ----------

def embed_missing(session) -> int:
    """Рахує ембединги для Concept і Chunk, у яких їх немає або змінився текст."""
    total = 0
    queries = {
        "Concept": "MATCH (n:Concept) RETURN elementId(n) AS id, "
                   "n.name + coalesce(': ' + n.definition, '') AS text, n.embedding_text AS old",
        "Chunk": "MATCH (n:Chunk) RETURN elementId(n) AS id, n.text AS text, n.embedding_text AS old",
    }
    for query in queries.values():
        rows = [r for r in session.run(query) if r["text"] != r["old"]]
        vectors = embed([r["text"] for r in rows])
        session.run("""
            UNWIND $rows AS row
            MATCH (n) WHERE elementId(n) = row.id
            CALL db.create.setNodeVectorProperty(n, 'embedding', row.vector)
            SET n.embedding_text = row.text""",
            rows=[{"id": r["id"], "text": r["text"], "vector": v} for r, v in zip(rows, vectors)])
        total += len(rows)
    return total


# ---------- повний етап ----------

def load_all(driver, only: list[str] | None = None, with_embeddings: bool = True) -> dict:
    """Завантажує фрагменти й усі валідні витягування; невалідні — у лог з причиною."""
    chunks = list(iter_chunks())
    course_by_chunk = {c["chunk_id"]: c["course"] for c in chunks}
    aliases = load_aliases()
    results = validate_all(only=only)
    stats = {"chunks": len(chunks), "loaded": 0, "rejected": 0, "orphans_deleted": 0, "embedded": 0}
    with driver.session() as session:
        ensure_schema(session)
        load_chunks(session, chunks)
        with LOAD_LOG.open("a", encoding="utf-8") as log:
            for res in results:
                if not res.ok:
                    stats["rejected"] += 1
                    log.write(json.dumps({"file": res.path.name, "errors": res.errors},
                                         ensure_ascii=False) + "\n")
                    continue
                ext = res.extraction
                session.execute_write(lambda tx: load_extraction(
                    tx, ext, course_by_chunk.get(ext.chunk_id), aliases))
                stats["loaded"] += 1
        stats["orphans_deleted"] = delete_orphans(session)
        if with_embeddings:
            stats["embedded"] = embed_missing(session)
    return stats
