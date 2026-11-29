import pathlib, yaml, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from cmp import norm, load, match
from decisions import D

REPO = pathlib.Path(r"D:/homework/m1sem/veritas-kg")
GOLD = REPO / "eval/gold_extraction"
summary = {}
tot = {}

def ekey(t, n):
    return (t, norm(n))

for c, dec in D.items():
    both, o1, o2, r1, r2 = match(c)
    use2 = set(dec.get("use2", []))
    # ручні еквівалентності
    for t, n1, n2, pick in dec.get("eq", []):
        a = next(e for e in o1 if e["type"] == t and e["name"] == n1)
        b = next(e for e in o2 if e["type"] == t and e["name"] == n2)
        o1.remove(a); o2.remove(b); both.append((a, b))
        if pick == 2:
            use2.add(n1)
    map1, map2 = {}, {}   # norm name -> canonical name (per annotator)
    final = []
    for a, b in both:
        name = b["name"] if a["name"] in use2 else a["name"]
        final.append({"type": a["type"], "name": name})
        map1[a["name"]] = name; map2[b["name"]] = name
    cnt = {"both": len(both), "only1_kept": 0, "only1_dropped": 0, "only2_kept": 0, "only2_dropped": 0}
    for side, items, drops, mp in (("1", o1, dec.get("drop1", []), map1), ("2", o2, dec.get("drop2", []), map2)):
        for x in drops:
            assert any(e["name"] == x for e in items), (c, side, x)
        for e in items:
            if e["name"] in drops:
                cnt[f"only{side}_dropped"] += 1
            else:
                cnt[f"only{side}_kept"] += 1
                final.append({"type": e["type"], "name": e["name"]})
                mp[e["name"]] = e["name"]
    names = {e["name"] for e in final}
    assert len(names) == len(final), c

    def look(mp, n):
        if n in mp:
            return mp[n]
        hits = {v for k, v in mp.items() if norm(k) == norm(n)}
        assert len(hits) <= 1, (c, n, hits)
        if not hits:
            print("  unresolved endpoint", c, n)
        return hits.pop() if hits else None

    def canon(rels, mp, rdrop):
        out = {}
        for r in rels:
            f, t = look(mp, r["from"]), look(mp, r["to"])
            dropped = (r["type"], r["from"], r["to"]) in rdrop or f is None or t is None
            k = (r["type"], f or "?" + r["from"], t or "?" + r["to"])
            out[k] = (None if dropped else {"type": r["type"], "from": f, "to": t})
        return out
    for side, rels in (("1", r1), ("2", r2)):
        for x in dec.get(f"rdrop{side}", []):
            assert any((r["type"], r["from"], r["to"]) == x for r in rels), (c, side, x)
    c1 = canon(r1, map1, dec.get("rdrop1", []))
    c2 = canon(r2, map2, dec.get("rdrop2", []))
    rc = {"both": 0, "only1_kept": 0, "only1_dropped": 0, "only2_kept": 0, "only2_dropped": 0}
    frels = []
    for k in c1:
        if k in c2:
            rc["both"] += 1
            r = c1[k] or c2[k]
            assert r is not None, (c, k)
            frels.append(r)
    for side, cs, other in (("1", c1, c2), ("2", c2, c1)):
        for k, r in cs.items():
            if k in other:
                continue
            if r is None:
                rc[f"only{side}_dropped"] += 1
            else:
                rc[f"only{side}_kept"] += 1
                frels.append(r)
    for r in frels:
        assert r["from"] in names and r["to"] in names, (c, r)
    union_e = sum(cnt.values()); union_r = sum(rc.values())
    summary[c] = {
        "entities": {**cnt, "agreement": round(cnt["both"] / union_e, 3) if union_e else 1.0},
        "relations": {**rc, "agreement": round(rc["both"] / union_r, 3) if union_r else 1.0},
    }
    for kind, d in (("entities", cnt), ("relations", rc)):
        for k, v in d.items():
            tot.setdefault(kind, {}).setdefault(k, 0)
            tot[kind][k] += v
    # запис gold
    path = GOLD / f"{c}.yaml"
    text = path.read_text(encoding="utf-8")
    header = "".join(l + "\n" for l in text.splitlines() if l.startswith("#"))
    old = yaml.safe_load(text)
    doc = {"chunk_id": old["chunk_id"], "file": old["file"], "pages": old["pages"],
           "annotator": "панель: 2 анотатори + арбітр", "done": True,
           "entities": final, "relations": frels}
    path.write_text(header + yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")

for kind in tot:
    u = sum(tot[kind].values())
    tot[kind]["agreement_pooled"] = round(tot[kind]["both"] / u, 3)
    tot[kind]["agreement_mean"] = round(sum(s[kind]["agreement"] for s in summary.values()) / len(summary), 3)
out = {"chunks": summary, "totals": tot}
(REPO / "eval/panel/gold/arbiter.yaml").write_text(
    "# Арбітраж двох незалежних анотаторів: збіг за типом і нормалізованою назвою,\n"
    "# розбіжності вирішені за текстом фрагмента і правилами ontology.yaml.\n"
    "# agreement = |both| / |union|.\n"
    + yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8")
print(yaml.safe_dump(tot, allow_unicode=True, sort_keys=False))
for c, s in summary.items():
    print(c, s["entities"]["agreement"], s["relations"]["agreement"])
