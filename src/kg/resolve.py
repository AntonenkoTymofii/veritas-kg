"""Етап resolve: пошук кандидатів у дублікати серед Concept і Tool.

Нічого не зливається автоматично. Пропозиції записуються в data/aliases.yaml
зі статусом pending. Людина змінює статус на approved або rejected, і load
застосовує лише approved. Рішення людини при повторному запуску зберігаються.

Ознаки дубліката:
  * abbr   — одна назва є абревіатурою іншої («SDN» і «Програмно-визначена мережа (SDN)»);
  * parens — назви збігаються без уточнення в дужках;
  * lang   — name_en однієї сутності дорівнює назві іншої (UA/EN);
  * embed  — косинусна близькість ембедингів назв ≥ порогу.
"""
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import yaml

from kg import config
from kg.textnorm import normalize

TYPES = ("Concept", "Tool")
EMBED_THRESHOLD = 0.85
ALIASES = config.DATA / "aliases.yaml"

_PARENS = re.compile(r"\s*\(([^)]*)\)\s*")


@dataclass
class Name:
    """Одна сутність (за нормалізованим ключем) з усіма її варіантами в корпусі."""
    type: str
    key: str
    forms: dict[str, int] = field(default_factory=dict)   # варіант назви -> скільки разів
    name_en: set[str] = field(default_factory=set)

    @property
    def display(self) -> str:
        """Найчастіший варіант; за рівності — довший (він зазвичай містить абревіатуру)."""
        return max(self.forms, key=lambda f: (self.forms[f], len(f)))

    @property
    def count(self) -> int:
        return sum(self.forms.values())


def collect_names(extracted_dir: Path = config.EXTRACTED) -> list[Name]:
    """Збирає Concept і Tool з усіх файлів витягування."""
    names: dict[tuple[str, str], Name] = {}
    for path in sorted(extracted_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for ent in data.get("entities", []):
            if ent.get("type") not in TYPES:
                continue
            key = (ent["type"], normalize(ent["name"]))
            item = names.setdefault(key, Name(ent["type"], key[1]))
            item.forms[ent["name"]] = item.forms.get(ent["name"], 0) + 1
            if (ent.get("props") or {}).get("name_en"):
                item.name_en.add(normalize(ent["props"]["name_en"]))
    return list(names.values())


def strip_parens(name: str) -> str:
    """«Програмно-визначена мережа (SDN)» -> «програмно-визначена мережа»."""
    return normalize(_PARENS.sub(" ", name))


def abbreviations(name: str) -> set[str]:
    """Можливі абревіатури назви: з дужок і з перших літер слів («ПЕ», «SDN»)."""
    result = {normalize(m) for m in _PARENS.findall(name)}
    words = re.findall(r"[^\W\d_]+", _PARENS.sub(" ", name))
    if len(words) >= 2:
        result.add(normalize("".join(w[0] for w in words)))
    return {a for a in result if a}


def rule_reason(a: Name, b: Name) -> str | None:
    """Ознака дубліката за правилами (без ембедингів) або None."""
    for x, y in ((a, b), (b, a)):
        short = strip_parens(y.display)
        if len(short.split()) == 1 and short in abbreviations(x.display):
            return "abbr"
    if strip_parens(a.display) == strip_parens(b.display):
        return "parens"
    if a.key in b.name_en or b.key in a.name_en or (a.name_en & b.name_en):
        return "lang"
    return None


def embedding_similarity(names: list[Name]) -> dict[tuple[int, int], float]:
    """Косинусна близькість назв для всіх пар одного типу (ембединги нормовані)."""
    from kg.embed import embed
    vectors = embed([n.display for n in names])
    sims = {}
    for i, j in combinations(range(len(names)), 2):
        if names[i].type == names[j].type:
            sims[(i, j)] = sum(x * y for x, y in zip(vectors[i], vectors[j]))
    return sims


def find_candidates(names: list[Name], sims: dict[tuple[int, int], float] | None = None,
                    threshold: float = EMBED_THRESHOLD) -> list[dict]:
    """Групує ймовірні дублікати (транзитивно) і повертає пропозиції для aliases.yaml."""
    sims = sims or {}
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    reasons: dict[int, dict] = defaultdict(dict)
    for i, j in combinations(range(len(names)), 2):
        if names[i].type != names[j].type:
            continue
        reason = rule_reason(names[i], names[j])
        score = sims.get((i, j), 0.0)
        if not reason and score >= threshold:
            reason = "embed"
        if reason:
            parent[find(i)] = find(j)
            reasons[(i, j)] = {"reason": reason, "score": round(score, 3)}

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(names)):
        groups[find(i)].append(i)
    proposals = []
    for members in groups.values():
        if len(members) < 2:
            continue
        items = sorted((names[i] for i in members), key=lambda n: (-n.count, -len(n.display)))
        pair_info = [{"a": names[i].display, "b": names[j].display, **info}
                     for (i, j), info in reasons.items() if i in members]
        proposals.append({
            "type": items[0].type,
            "canonical": items[0].display,
            "aliases": [n.display for n in items[1:]],
            "status": "pending",
            "evidence": pair_info,
        })
    return sorted(proposals, key=lambda p: (p["type"], p["canonical"]))


def _group_id(entry: dict) -> tuple:
    """Ідентичність пропозиції: тип + множина всіх назв групи."""
    return entry["type"], frozenset(normalize(n) for n in [entry["canonical"], *entry["aliases"]])


def merge_with_existing(proposals: list[dict], path: Path = ALIASES) -> list[dict]:
    """Зберігає рішення людини: якщо група вже є з approved/rejected, лишаємо її як є."""
    if not path.exists():
        return proposals
    existing = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    decided = {_group_id(e): e for e in existing if e.get("status") in ("approved", "rejected")}
    result = list(decided.values())
    for prop in proposals:
        if _group_id(prop) not in decided:
            result.append(prop)
    return sorted(result, key=lambda p: (p["status"] != "pending", p["type"], p["canonical"]))


def write_aliases(entries: list[dict], path: Path = ALIASES) -> None:
    """Записує aliases.yaml з поясненням для людини на початку."""
    header = ("# Пропозиції злиття дублікатів (resolve). Змініть status на approved або rejected.\n"
              "# load застосовує лише approved: усі aliases зливаються в canonical.\n"
              "# canonical можна виправити вручну; повторний resolve рішень не перезапише.\n")
    body = yaml.safe_dump(entries, allow_unicode=True, sort_keys=False, width=120)
    path.write_text(header + body, encoding="utf-8")


def resolve(use_embeddings: bool = True, threshold: float = EMBED_THRESHOLD) -> list[dict]:
    """Повний етап: зібрати назви, знайти кандидатів, записати aliases.yaml."""
    names = collect_names()
    sims = embedding_similarity(names) if use_embeddings and names else {}
    entries = merge_with_existing(find_candidates(names, sims, threshold))
    write_aliases(entries)
    return entries
