"""Pydantic-моделі файлу витягування, згенеровані з ontology.yaml.

Файл data/extracted/<chunk_id>.json має вигляд:
{
  "chunk_id": "lab-3-001",
  "entities":  [{"type": "Concept", "name": "...", "props": {...}, "evidence": "..."}],
  "relations": [{"type": "USES", "from": {"type": "Lab", "name": "..."},
                 "to": {"type": "Tool", "name": "..."}, "evidence": "..."}]
}
Типи вузлів, дозволені властивості й кінці зв'язків беруться ТІЛЬКИ з онтології.
"""
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from kg import config
from kg.textnorm import normalize


@lru_cache
def load_ontology(path: Path = config.ONTOLOGY) -> dict:
    """Читає ontology.yaml (кешується)."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def as_list(value) -> list[str]:
    """«Concept» -> ["Concept"]; ["Lab", "Concept"] лишається списком."""
    return value if isinstance(value, list) else [value]


def extractable_types(onto: dict) -> list[str]:
    """Типи вузлів, які витягує модель (усі, крім Chunk)."""
    return [name for name, spec in onto["nodes"].items() if spec.get("extract_when") != "never"]


def relation_types(onto: dict) -> list[str]:
    """Типи зв'язків, які витягує модель (MENTIONED_IN створює load)."""
    return [name for name in onto["relations"] if name != "MENTIONED_IN"]


def build_models(onto: dict):
    """Створює класи EntityRef, Entity, Relation, Extraction під конкретну онтологію."""
    node_types = extractable_types(onto)
    rel_types = relation_types(onto)
    max_words = onto["rules"]["evidence_max_words"]
    NodeType = Literal[tuple(node_types)]
    RelType = Literal[tuple(rel_types)]

    def check_evidence(value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("evidence порожній")
        if len(value.split()) > max_words:
            raise ValueError(f"evidence довший за {max_words} слів")
        return value

    class EntityRef(BaseModel):
        """Посилання на сутність у зв'язку: тип + назва."""
        model_config = ConfigDict(extra="forbid")
        type: NodeType
        name: str = Field(min_length=1)

        def key(self) -> tuple[str, str]:
            return self.type, normalize(self.name)

    class Entity(EntityRef):
        """Сутність, витягнута з фрагмента, з цитатою-доказом."""
        props: dict[str, str | int | None] = Field(default_factory=dict)
        evidence: str

        _check_evidence = field_validator("evidence")(lambda cls, v: check_evidence(v))

        @model_validator(mode="after")
        def props_from_ontology(self):
            allowed = set(onto["nodes"][self.type]["props"]) - {"name"}
            extra = set(self.props) - allowed
            if extra:
                raise ValueError(f"{self.type}: недозволені властивості {sorted(extra)}")
            kinds = onto["nodes"][self.type].get("kind_values")
            if kinds and self.props.get("kind") not in (None, *kinds):
                raise ValueError(f"{self.type}.kind має бути одним з {kinds}")
            self.props = {k: v for k, v in self.props.items() if v not in (None, "")}
            return self

    class Relation(BaseModel):
        """Зв'язок між двома сутностями з цитатою-доказом."""
        model_config = ConfigDict(extra="forbid", populate_by_name=True)
        type: RelType
        source: EntityRef = Field(alias="from")
        target: EntityRef = Field(alias="to")
        evidence: str

        _check_evidence = field_validator("evidence")(lambda cls, v: check_evidence(v))

        @model_validator(mode="after")
        def endpoints_from_ontology(self):
            spec = onto["relations"][self.type]
            if spec["from"] != "*" and self.source.type not in as_list(spec["from"]):
                raise ValueError(f"{self.type}: початок має бути {spec['from']}, а не {self.source.type}")
            if self.target.type not in as_list(spec["to"]):
                raise ValueError(f"{self.type}: кінець має бути {spec['to']}, а не {self.target.type}")
            return self

    class Extraction(BaseModel):
        """Увесь файл витягування для одного фрагмента."""
        model_config = ConfigDict(extra="forbid")
        chunk_id: str
        entities: list[Entity] = Field(default_factory=list)
        relations: list[Relation] = Field(default_factory=list)

        @model_validator(mode="after")
        def relations_point_to_entities(self):
            if not onto["rules"].get("relation_endpoints_must_be_in_entities"):
                return self
            known = {e.key() for e in self.entities}
            for rel in self.relations:
                for end in (rel.source, rel.target):
                    if end.key() not in known:
                        raise ValueError(f"зв'язок {rel.type}: «{end.name}» ({end.type}) немає серед entities")
            return self

    return EntityRef, Entity, Relation, Extraction


@lru_cache
def extraction_model():
    """Клас Extraction для поточної онтології."""
    return build_models(load_ontology())[3]
