"""Контроль якості: статистика витягування, здоров'я графа, precision/recall за ручною розміткою."""
import json
import random
import re
from collections import Counter
from pathlib import Path

import yaml
from neo4j import READ_ACCESS

from kg import config
from kg.ingest import iter_chunks
from kg.load import canonical, load_aliases
from kg.validate import validate_all

GOLD = config.ROOT / "eval" / "gold_extraction"
HEALTH_CYPHER = config.ROOT / "scripts" / "graph_health.cypher"


# ---------- статистика витягування ----------

def extraction_stats() -> dict:
    """Скільки файлів валідні, скільки сутностей і зв'язків кожного типу."""
    results = validate_all()
    ents, rels = Counter(), Counter()
    evidence_errors = 0
    for res in results:
        evidence_errors += sum("evidence не знайдено" in e for e in res.errors)
        if res.extraction:
            ents.update(e.type for e in res.extraction.entities)
            rels.update(r.type for r in res.extraction.relations)
    ok = sum(r.ok for r in results)
    return {
        "files": len(results), "valid": ok, "invalid": len(results) - ok,
        "evidence_not_found": evidence_errors,
        "entities": dict(ents), "relations": dict(rels),
        "entities_per_chunk": round(sum(ents.values()) / ok, 1) if ok else 0,
        "relations_per_chunk": round(sum(rels.values()) / ok, 1) if ok else 0,
        "invalid_files": {r.path.name: r.errors for r in results if not r.ok},
    }


# ---------- здоров'я графа ----------

def health_queries(path: Path = HEALTH_CYPHER) -> list[tuple[str, str]]:
    """Читає scripts/graph_health.cypher: блоки «// назва» + запит, розділені «;»."""
    queries = []
    for block in re.split(r";\s*$", path.read_text(encoding="utf-8"), flags=re.M):
        lines = [ln for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        title = lines[0].lstrip("/ ").strip() if lines[0].startswith("//") else "запит"
        body = "\n".join(ln for ln in lines if not ln.startswith("//"))
        if body:
            queries.append((title, body))
    return queries


def graph_health(driver) -> list[tuple[str, list[dict]]]:
    """Виконує запити здоров'я графа (лише читання)."""
    out = []
    with driver.session(default_access_mode=READ_ACCESS) as session:
        for title, query in health_queries():
            rows = session.execute_read(lambda tx: [r.data() for r in tx.run(query)])
            out.append((title, rows))
    return out


# ---------- ручна розмітка (gold) ----------

def sample_chunks(n: int = 20, seed: int = 42) -> list[dict]:
    """Випадкова (відтворювана) вибірка фрагментів, пропорційна курсам."""
    chunks = list(iter_chunks())
    rng = random.Random(seed)
    by_course: dict[str, list[dict]] = {}
    for c in chunks:
        by_course.setdefault(c["course"] or "-", []).append(c)
    picked = []
    for course, items in sorted(by_course.items()):
        quota = max(1, round(n * len(items) / len(chunks)))
        picked += rng.sample(items, min(quota, len(items)))
    rng.shuffle(picked)
    return sorted(picked[:n], key=lambda c: c["chunk_id"])


def write_gold_templates(n: int = 20, seed: int = 42, out_dir: Path = GOLD) -> list[Path]:
    """Порожні шаблони для ручної розмітки (без тексту лекцій: його дивимось через show)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in sample_chunks(n, seed):
        path = out_dir / f"{c['chunk_id']}.yaml"
        if path.exists():               # не перезаписуємо вже розмічене
            paths.append(path)
            continue
        template = {
            "chunk_id": c["chunk_id"], "file": c["file"], "pages": f"{c['page']}-{c['page_end']}",
            "annotator": "", "done": False,
            "entities": [], "relations": [],
        }
        header = (f"# Ручна розмітка фрагмента {c['chunk_id']}.\n"
                  f"# Текст: python -m kg.pipeline show {c['chunk_id']}\n"
                  "# entities: - {type: Concept, name: \"...\"}   (типи з ontology.yaml)\n"
                  "# relations: - {type: USES, from: \"назва\", to: \"назва\"}\n"
                  "# Розмічайте САМОСТІЙНО, не дивлячись у data/extracted. Після завершення done: true.\n")
        path.write_text(header + yaml.safe_dump(template, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
        paths.append(path)
    return paths


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def _entity_keys(items: list[dict], aliases: dict) -> set[tuple[str, str]]:
    return {(e["type"], canonical(e["type"], e["name"], aliases)[0]) for e in items}


def _relation_keys(items: list[dict], name_types: dict, aliases: dict) -> set[tuple]:
    keys = set()
    for r in items:
        src, dst = r["from"], r["to"]
        src_name = src["name"] if isinstance(src, dict) else src
        dst_name = dst["name"] if isinstance(dst, dict) else dst
        src_type = src["type"] if isinstance(src, dict) else name_types.get(src_name, "?")
        dst_type = dst["type"] if isinstance(dst, dict) else name_types.get(dst_name, "?")
        keys.add((r["type"], canonical(src_type, src_name, aliases)[0],
                  canonical(dst_type, dst_name, aliases)[0]))
    return keys


def evaluate_extraction(gold_dir: Path = GOLD, extracted_dir: Path = config.EXTRACTED) -> dict:
    """Precision/recall витягування проти ручної розмітки (лише файли з done: true)."""
    aliases = load_aliases()
    counts = {"entities": [0, 0, 0], "relations": [0, 0, 0]}
    per_type: dict[str, list[int]] = {}
    used = []
    for gold_path in sorted(gold_dir.glob("*.yaml")):
        gold = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
        pred_path = extracted_dir / f"{gold['chunk_id']}.json"
        if not gold.get("done") or not pred_path.exists():
            continue
        pred = json.loads(pred_path.read_text(encoding="utf-8"))
        used.append(gold["chunk_id"])
        g_ent, p_ent = _entity_keys(gold["entities"], aliases), _entity_keys(pred["entities"], aliases)
        g_types = {e["name"]: e["type"] for e in gold["entities"]}
        g_rel = _relation_keys(gold["relations"], g_types, aliases)
        p_rel = _relation_keys(pred["relations"], {}, aliases)
        for name, (g, p) in {"entities": (g_ent, p_ent), "relations": (g_rel, p_rel)}.items():
            counts[name][0] += len(g & p)
            counts[name][1] += len(p - g)
            counts[name][2] += len(g - p)
        for t in {k[0] for k in g_ent | p_ent}:
            c = per_type.setdefault(t, [0, 0, 0])
            g_t = {k for k in g_ent if k[0] == t}
            p_t = {k for k in p_ent if k[0] == t}
            c[0] += len(g_t & p_t); c[1] += len(p_t - g_t); c[2] += len(g_t - p_t)
    return {"chunks": used,
            "entities": _prf(*counts["entities"]), "relations": _prf(*counts["relations"]),
            "entities_by_type": {t: _prf(*c) for t, c in sorted(per_type.items())}}
