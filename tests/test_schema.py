"""Тести pydantic-схеми, згенерованої з ontology.yaml, і перевірки цитат."""
import json

import pytest
from pydantic import ValidationError

from kg.schema import extraction_model
from kg.validate import evidence_in_text, validate_file

TEXT = ("Лабораторна робота 3: Вступ до SDN. SDN — це нова мережева парадигма. "
        "Він відокремлює площину керування від площини даних. Увімкнути контролера ONOS.")

LAB = {"type": "Lab", "name": "Лабораторна робота 3", "props": {"number": 3},
       "evidence": "Лабораторна робота 3: Вступ до SDN"}
SDN = {"type": "Concept", "name": "SDN", "evidence": "SDN — це нова мережева парадигма"}
ONOS = {"type": "Tool", "name": "ONOS", "props": {"kind": "platform"},
        "evidence": "Увімкнути контролера ONOS"}


def extraction(**overrides) -> dict:
    data = {"chunk_id": "lab-3-001", "entities": [LAB, SDN, ONOS], "relations": [
        {"type": "USES", "from": {"type": "Lab", "name": "Лабораторна робота 3"},
         "to": {"type": "Tool", "name": "ONOS"}, "evidence": "Увімкнути контролера ONOS"}]}
    data.update(overrides)
    return data


def test_valid_extraction():
    ext = extraction_model().model_validate(extraction())
    assert ext.relations[0].source.name == "Лабораторна робота 3"


@pytest.mark.parametrize("bad, message", [
    ({"entities": [{**SDN, "type": "Person"}]}, "type"),                       # тип не з онтології
    ({"entities": [{**SDN, "props": {"color": "red"}}]}, "недозволені"),      # чужа властивість
    ({"entities": [{**ONOS, "props": {"kind": "car"}}]}, "kind"),
    ({"entities": [{**SDN, "evidence": " ".join(["слово"] * 26)}]}, "25"),     # довга цитата
    ({"entities": [{**SDN, "evidence": "  "}]}, "порожній"),
])
def test_invalid_entities(bad, message):
    with pytest.raises(ValidationError, match=message):
        extraction_model().model_validate(extraction(relations=[], **bad))


def test_relation_with_wrong_endpoint_type():
    rel = {"type": "USES", "from": {"type": "Lab", "name": "Лабораторна робота 3"},
           "to": {"type": "Concept", "name": "SDN"}, "evidence": "ONOS"}
    with pytest.raises(ValidationError, match="кінець має бути"):
        extraction_model().model_validate(extraction(relations=[rel]))


def test_relation_with_wrong_start_type():
    rel = {"type": "USES", "from": {"type": "Tool", "name": "ONOS"},
           "to": {"type": "Tool", "name": "ONOS"}, "evidence": "ONOS"}
    with pytest.raises(ValidationError, match="початок має бути"):
        extraction_model().model_validate(extraction(relations=[rel]))


def test_relation_to_unknown_entity():
    rel = {"type": "USES", "from": {"type": "Lab", "name": "Лабораторна робота 3"},
           "to": {"type": "Tool", "name": "Mininet"}, "evidence": "Mininet"}
    with pytest.raises(ValidationError, match="немає серед entities"):
        extraction_model().model_validate(extraction(relations=[rel]))


def test_mentioned_in_is_not_extractable():
    rel = {"type": "MENTIONED_IN", "from": {"type": "Concept", "name": "SDN"},
           "to": {"type": "Concept", "name": "SDN"}, "evidence": "SDN"}
    with pytest.raises(ValidationError):
        extraction_model().model_validate(extraction(relations=[rel]))


def test_evidence_matching_tolerates_spaces_and_quotes():
    assert evidence_in_text("площину  керування\nвід площини", TEXT)
    assert evidence_in_text("комп'ютер", "комп’ютер")
    assert not evidence_in_text("площина керування", TEXT)   # не дослівно


def test_validate_file_detects_hallucinated_evidence(tmp_path):
    data = extraction()
    data["entities"][1] = {**SDN, "evidence": "SDN винайшли у 1970 році"}
    path = tmp_path / "lab-3-001.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    res = validate_file(path, {"lab-3-001": TEXT})
    assert not res.ok and "evidence не знайдено" in res.errors[0]


def test_validate_file_checks_chunk_id(tmp_path):
    path = tmp_path / "other-001.json"
    path.write_text(json.dumps(extraction(), ensure_ascii=False), encoding="utf-8")
    res = validate_file(path, {"lab-3-001": TEXT})
    assert any("не збігається" in e for e in res.errors)
