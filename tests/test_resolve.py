"""Тести resolve: правила пошуку дублікатів і збереження рішень людини."""
import yaml

from kg.resolve import Name, abbreviations, find_candidates, merge_with_existing, rule_reason


def n(type_: str, display: str, count: int = 1, name_en: set | None = None) -> Name:
    return Name(type_, display.lower(), {display: count}, name_en or set())


def test_abbreviations_from_parens_and_initials():
    assert "sdn" in abbreviations("Програмно-визначена мережа (SDN)")
    assert "пе" in abbreviations("Процесорний елемент")


def test_rules():
    assert rule_reason(n("Concept", "Програмно-визначена мережа (SDN)"), n("Concept", "SDN")) == "abbr"
    assert rule_reason(n("Concept", "Процесорний елемент (ПЕ)"), n("Concept", "Процесорний елемент")) == "parens"
    assert rule_reason(n("Concept", "Лінійна регресія", name_en={"linear regression"}),
                       n("Concept", "Linear regression")) == "lang"
    assert rule_reason(n("Concept", "Площина керування"), n("Concept", "Площина даних")) is None


def test_groups_are_transitive_and_canonical_is_most_frequent():
    names = [n("Concept", "SDN", 1), n("Concept", "Програмно-визначена мережа (SDN)", 3),
             n("Concept", "Програмно-визначена мережа", 1), n("Tool", "ONOS")]
    [group] = find_candidates(names)
    assert group["canonical"] == "Програмно-визначена мережа (SDN)"
    assert set(group["aliases"]) == {"SDN", "Програмно-визначена мережа"}
    assert group["status"] == "pending"


def test_different_types_never_merge():
    assert find_candidates([n("Concept", "Docker"), n("Tool", "Docker (D)")]) == []


def test_embedding_threshold():
    names = [n("Concept", "Нейронна мережа"), n("Concept", "Нейронні мережі")]
    assert find_candidates(names, {(0, 1): 0.9}, threshold=0.85)[0]["evidence"][0]["reason"] == "embed"
    assert find_candidates(names, {(0, 1): 0.5}, threshold=0.85) == []


def test_embedding_ignores_siblings_and_hyponyms():
    siblings = [n("Concept", "Статичне планування"), n("Concept", "Динамічне планування")]
    hyponym = [n("Concept", "Планування"), n("Concept", "Задача планування")]
    for pair in (siblings, hyponym):
        assert find_candidates(pair, {(0, 1): 0.95}) == []


def test_embedding_ignores_negation_and_numbers():
    negation = [n("Concept", "Залежність, що перешкоджає векторизації"),
                n("Concept", "Залежність, що не перешкоджає векторизації")]
    numbers = [n("Concept", "Норма ℓ1"), n("Concept", "Норма ℓ2")]
    for pair in (negation, numbers):
        assert find_candidates(pair, {(0, 1): 0.97}) == []


def test_embedding_accepts_translation():
    names = [n("Concept", "Лінійна регресія"), n("Concept", "Linear regression")]
    assert find_candidates(names, {(0, 1): 0.9})[0]["evidence"][0]["reason"] == "embed"


def test_human_decisions_are_kept(tmp_path):
    path = tmp_path / "aliases.yaml"
    path.write_text(yaml.safe_dump([
        {"type": "Concept", "canonical": "SDN", "aliases": ["Програмно-визначена мережа"],
         "status": "rejected"}], allow_unicode=True), encoding="utf-8")
    fresh = [{"type": "Concept", "canonical": "Програмно-визначена мережа", "aliases": ["SDN"],
              "status": "pending"},
             {"type": "Tool", "canonical": "NumPy", "aliases": ["numpy lib"], "status": "pending"}]
    merged = merge_with_existing(fresh, path)
    assert [(e["canonical"], e["status"]) for e in merged] == [("NumPy", "pending"), ("SDN", "rejected")]


def test_manual_pending_survives_rerun(tmp_path):
    path = tmp_path / "aliases.yaml"
    path.write_text(yaml.safe_dump([
        {"type": "Concept", "canonical": "Задача планування", "aliases": ["Задача розкладу"],
         "status": "pending", "evidence": [{"reason": "manual"}]},
        {"type": "Concept", "canonical": "Старе", "aliases": ["Авто"], "status": "pending",
         "evidence": [{"reason": "embed"}]}], allow_unicode=True), encoding="utf-8")
    merged = merge_with_existing([], path)
    assert [e["canonical"] for e in merged] == ["Задача планування"]
