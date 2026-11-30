"""Інтеграційний тест load: подвійне завантаження не створює дублікатів.

Потрібен запущений Neo4j (інакше тест пропускається). Використовуються лише
тестові вузли з унікальними назвами, які після тесту видаляються.
"""
import pytest

from kg.load import canonical, delete_orphans, ensure_schema, load_chunks, load_extraction
from kg.schema import extraction_model

CHUNK = {"chunk_id": "zz-test-001", "file": "test.pdf", "title": "test", "course": None,
         "page": 1, "page_end": 1, "n_words": 12,
         "text": "Тестова лабораторна Зета використовує інструмент Омега-Тест для поняття Каппа."}
EXT = {"chunk_id": "zz-test-001", "entities": [
    {"type": "Lab", "name": "Тестова лабораторна Зета", "evidence": "Тестова лабораторна Зета"},
    {"type": "Tool", "name": "Омега-Тест", "evidence": "інструмент Омега-Тест"},
    {"type": "Concept", "name": "Каппа", "evidence": "поняття Каппа"},
], "relations": [
    {"type": "USES", "from": {"type": "Lab", "name": "Тестова лабораторна Зета"},
     "to": {"type": "Tool", "name": "Омега-Тест"}, "evidence": "використовує інструмент Омега-Тест"},
    {"type": "PRACTICES", "from": {"type": "Lab", "name": "Тестова лабораторна Зета"},
     "to": {"type": "Concept", "name": "Каппа"}, "evidence": "для поняття Каппа"},
]}
NAMES = ["Тестова лабораторна Зета", "Омега-Тест", "Каппа"]


@pytest.fixture
def session():
    try:
        from kg.db import get_driver
        driver = get_driver()
    except Exception as e:  # немає .env або Neo4j не запущений
        pytest.skip(f"Neo4j недоступний: {e}")
    with driver.session() as s:
        ensure_schema(s)
        yield s
        s.run("MATCH (n) WHERE n.name IN $names DETACH DELETE n", names=NAMES)
        s.run("MATCH (c:Chunk {chunk_id: 'zz-test-001'}) DETACH DELETE c")
    driver.close()


def counts(s) -> tuple[int, int]:
    nodes = s.run("MATCH (n) WHERE n.name IN $names RETURN count(n) AS c", names=NAMES).single()["c"]
    rels = s.run("MATCH (n)-[r]->() WHERE n.name IN $names RETURN count(r) AS c",
                 names=NAMES).single()["c"]
    return nodes, rels


def test_double_load_is_idempotent(session):
    ext = extraction_model().model_validate(EXT)
    load_chunks(session, [CHUNK])
    load_extraction(session, ext, None, {})
    first = counts(session)
    load_chunks(session, [CHUNK])
    load_extraction(session, ext, None, {})
    delete_orphans(session)
    assert first == counts(session) == (3, 5)     # 3 вузли; 3 MENTIONED_IN + USES + PRACTICES


def test_relation_keeps_evidence_and_chunk(session):
    load_chunks(session, [CHUNK])
    load_extraction(session, extraction_model().model_validate(EXT), None, {})
    rel = session.run("MATCH (:Lab {name: 'Тестова лабораторна Зета'})-[r:USES]->() RETURN r").single()["r"]
    assert rel["chunk_ids"] == ["zz-test-001"]
    assert rel["evidence"] == ["використовує інструмент Омега-Тест"]


def test_approved_alias_merges_names():
    aliases = {("Tool", "omega"): "Омега-Тест"}
    assert canonical("Tool", "Omega", aliases) == canonical("Tool", "Омега-Тест", {})


def test_alias_chains_resolve_to_final_name(tmp_path):
    from kg.load import load_aliases
    import yaml
    path = tmp_path / "aliases.yaml"
    path.write_text(yaml.safe_dump([
        {"type": "Concept", "canonical": "Система (СНКС, VLIW)", "aliases": ["СНКС"], "status": "approved"},
        {"type": "Concept", "canonical": "СНКС", "aliases": ["СНКС (VLIW)"], "status": "approved"},
        {"type": "Concept", "canonical": "X", "aliases": ["Y"], "status": "approved"},
        {"type": "Concept", "canonical": "Y", "aliases": ["X"], "status": "approved"},   # цикл
        {"type": "Concept", "canonical": "Q", "aliases": ["R"], "status": "pending"}],
        allow_unicode=True), encoding="utf-8")
    aliases = load_aliases(path)
    assert canonical("Concept", "СНКС (VLIW)", aliases)[1] == "Система (СНКС, VLIW)"
    assert canonical("Concept", "R", aliases)[1] == "R"
    assert canonical("Concept", "X", aliases)[1] in {"X", "Y"}   # цикл не зависає
