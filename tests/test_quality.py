"""Тести метрик якості: precision/recall, вибірка, розбір cypher-файлу."""
import json

import yaml

from kg import quality


def test_prf():
    assert quality._prf(8, 2, 2) == {"tp": 8, "fp": 2, "fn": 2, "precision": 0.8, "recall": 0.8, "f1": 0.8}
    assert quality._prf(0, 0, 0)["f1"] == 0.0


def test_evaluate_extraction(tmp_path):
    gold, pred = tmp_path / "gold", tmp_path / "pred"
    gold.mkdir(); pred.mkdir()
    (gold / "c-001.yaml").write_text(yaml.safe_dump({
        "chunk_id": "c-001", "done": True,
        "entities": [{"type": "Tool", "name": "ONOS"}, {"type": "Lab", "name": "ЛР 3"},
                     {"type": "Concept", "name": "Лінійна регресія"}],
        "relations": [{"type": "USES", "from": "ЛР 3", "to": "ONOS"}]}, allow_unicode=True),
        encoding="utf-8")
    (gold / "c-002.yaml").write_text(yaml.safe_dump({"chunk_id": "c-002", "done": False,
                                                     "entities": [], "relations": []}), encoding="utf-8")
    (pred / "c-001.json").write_text(json.dumps({"chunk_id": "c-001", "entities": [
        {"type": "Tool", "name": "onos"}, {"type": "Lab", "name": "ЛР 3"},
        {"type": "Concept", "name": "Лiнiйна регресiя"}, {"type": "Concept", "name": "Зайве"}],
        "relations": [{"type": "USES", "from": {"type": "Lab", "name": "ЛР 3"},
                       "to": {"type": "Tool", "name": "ONOS"}}]}, ensure_ascii=False), encoding="utf-8")
    res = quality.evaluate_extraction(gold, pred)
    assert res["chunks"] == ["c-001"]                     # нерозмічений c-002 не враховується
    assert res["entities"]["tp"] == 3 and res["entities"]["fp"] == 1 and res["entities"]["fn"] == 0
    assert res["relations"]["f1"] == 1.0


def test_health_queries_parsed():
    queries = quality.health_queries()
    assert len(queries) >= 5
    assert all(title and "RETURN" in body for title, body in queries)
    assert not any(body.lstrip().startswith(("курси", ")")) for _, body in queries)  # «;» у коментарі
