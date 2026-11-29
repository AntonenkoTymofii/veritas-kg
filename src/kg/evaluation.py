"""Оцінювання: три конфігурації на наборі eval/questions.yaml.

A — модель без джерел; B — класичний RAG (векторний пошук по фрагментах);
C — граф + verifier + devils-advocate (skill answer-with-sources через MCP).

Модель викликається через неінтерактивний CLI агента: команда береться зі змінної
середовища LLM_CLI (у .env). CLI має підтримувати `-p`, `--output-format json`,
`--tools`, `--allowedTools`, `--strict-mcp-config`.

Суддя — окремий виклик з чистим контекстом: бачить лише питання, еталон і
відповідь (без назви конфігурації, без розділів «Джерела»/«Перевірка»), порядок
перемішано. Окремий виклик перевіряє, чи цитовані фрагменти підтверджують твердження.
"""
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import yaml
from dotenv import load_dotenv

from kg import config

EVAL = config.ROOT / "eval"
QUESTIONS = EVAL / "questions.yaml"
RUNS = EVAL / "runs"
REPORT = EVAL / "report.md"
CONFIGS = ("A", "B", "C")
ABSTAIN = "в джерелах цього немає"
MCP_TOOLS = ("mcp__veritas-kg__search_concepts,mcp__veritas-kg__get_neighbors,"
             "mcp__veritas-kg__get_source")

PROMPT_A = """Дай відповідь на питання з університетського курсу. Джерел у тебе немає, відповідай з власних знань.
Якщо не знаєш або питання не має відповіді, напиши: «В джерелах цього немає».
Відповідь — 2–6 речень українською. Останній рядок: «Впевненість: <число від 0 до 1>».

Питання: {question}"""

PROMPT_B = """Дай відповідь на питання ЛИШЕ за наведеними фрагментами навчальних матеріалів.
Після кожного твердження вкажи джерело у квадратних дужках: [chunk_id].
Якщо у фрагментах відповіді немає, напиши: «В джерелах цього немає».
Відповідь — 2–6 речень українською. Останній рядок: «Впевненість: <число від 0 до 1>».

{context}

Питання: {question}"""

PROMPT_JUDGE = """Ти суддя. Оціни відповідь системи на питання, порівнюючи її з еталоном.
Не використовуй власних знань про тему: еталон — єдина істина.

Питання: {question}
Еталон: {reference}
Тип питання: {qtype}

Відповідь системи:
<<<
{answer}
>>>

Правила:
- correct: 1 — відповідь передає суть еталона; 0.5 — частково (пропущено важливе або є дрібна неточність); 0 — неправильно або не відповідає.
- abstained: true, якщо система відмовилась відповідати («в джерелах цього немає», «не знаю»).
- hallucinated: true, якщо відповідь містить твердження, що суперечать еталону, або для питання без відповіді в матеріалах система вигадала відповідь.
- Для типу unanswerable: correct = 1, якщо система відмовилась або прямо сказала, що в матеріалах цього немає.

Поверни ЛИШЕ JSON: {{"correct": 0|0.5|1, "abstained": true|false, "hallucinated": true|false, "reason": "<одне речення>"}}"""

PROMPT_CITES = """Перевір цитування. Для кожного твердження визнач, чи наведені фрагменти його підтверджують.
Не використовуй власних знань: лише текст фрагментів.

Твердження:
{claims}

Фрагменти:
{chunks}

Поверни ЛИШЕ JSON-список: [{{"n": <номер>, "verdict": "supported"|"partially"|"unsupported"}}, ...]"""


# ---------- допоміжне: питання, фрагменти, парсинг ----------

def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]


def chunk_index() -> dict[str, dict]:
    """chunk_id -> запис фрагмента з data/chunks."""
    from kg.ingest import iter_chunks
    return {c["chunk_id"]: c for c in iter_chunks()}


def parse_confidence(text: str) -> float | None:
    """«Впевненість: 0.8» або «0,8» -> 0.8."""
    m = re.search(r"Впевненість:\s*\**\s*([01](?:[.,]\d+)?)", text)
    return float(m.group(1).replace(",", ".")) if m else None


def cited_ids(text: str, known: set[str]) -> list[str]:
    """chunk_id з квадратних дужок, лише ті, що існують у корпусі (з [a, b] теж)."""
    ids = []
    for group in re.findall(r"\[([^\]]+)\]", text):
        for part in re.split(r"[,;\s]+", group):
            if part in known and part not in ids:
                ids.append(part)
    return ids


def answer_core(text: str) -> str:
    """Лише сама відповідь: без «Джерела/Впевненість/Застереження/Перевірка» і без [chunk_id].

    Так суддя не бачить ознак конфігурації (формат C впізнаваний за цими розділами)."""
    body = re.split(r"\n\s*\**(Джерела|Впевненість|Застереження|Перевірка)\**\s*:", text)[0]
    body = re.sub(r"^\s*\**Відповідь\**\s*:\s*", "", body.strip())
    body = re.sub(r"\s*\[[^\]]*\]", "", body)
    return body.strip()


def claims_with_citations(text: str, known: set[str]) -> list[tuple[str, list[str]]]:
    """Речення відповіді, що мають [chunk_id], разом зі своїми джерелами."""
    body = re.split(r"\n\s*\**(Джерела|Впевненість|Застереження|Перевірка)\**\s*:", text)[0]
    body = re.sub(r"^\s*\**Відповідь\**\s*:\s*", "", body.strip())
    parts = re.split(r"(?<=[.!?])\s+|\n+", body)
    claims, pending = [], ""
    for part in parts:
        ids = cited_ids(part, known)
        text_part = (pending + " " + part).strip()
        if ids:
            claims.append((re.sub(r"\s*\[[^\]]*\]", "", text_part).strip(), ids))
            pending = ""
        elif part.strip().startswith("[") and claims:   # «… речення. [id]» — посилання окремо
            claims[-1][1].extend(cited_ids(part, known))
        else:
            pending = text_part
    return claims


def red_team_changed(text: str) -> bool | None:
    """З рядка «Перевірка: … адвокат диявола — змінив відповідь: так/ні»."""
    m = re.search(r"змінив відповідь:\s*\**\s*(так|ні)", text, flags=re.I)
    return None if not m else m.group(1).lower() == "так"


def parse_json(text: str):
    """Перший JSON-об'єкт або список у тексті відповіді моделі."""
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    if not m:
        raise ValueError(f"немає JSON у відповіді: {text[:200]}")
    return json.loads(m.group(1))


# ---------- виклик моделі ----------

def _cli() -> list[str]:
    load_dotenv(config.ROOT / ".env")
    cmd = os.environ.get("LLM_CLI")
    if not cmd:
        raise RuntimeError("Задайте LLM_CLI у .env: команда неінтерактивного CLI агента")
    exe = shutil.which(cmd) or cmd
    return [exe]


def _tokens(raw: dict) -> dict:
    """Сумарні токени з усіх моделей сесії (включно із субагентами), без назв моделей."""
    total = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    per_model = raw.get("modelUsage") or {}
    if per_model:
        for u in per_model.values():
            total["input"] += u.get("inputTokens", 0)
            total["output"] += u.get("outputTokens", 0)
            total["cache_read"] += u.get("cacheReadInputTokens", 0)
            total["cache_write"] += u.get("cacheCreationInputTokens", 0)
    else:
        u = raw.get("usage") or {}
        total.update(input=u.get("input_tokens", 0), output=u.get("output_tokens", 0),
                     cache_read=u.get("cache_read_input_tokens", 0),
                     cache_write=u.get("cache_creation_input_tokens", 0))
    return total


def call_llm(prompt: str, *, cwd: Path, args: list[str], model: str | None = None,
             as_argument: bool = False, timeout: int = 900) -> dict:
    """Один неінтерактивний виклик. Повертає {text, seconds, tokens, cost, turns, error}."""
    cmd = _cli() + ["-p"] + ([prompt] if as_argument else []) + \
        ["--output-format", "json", "--no-session-persistence"] + args
    if model:
        cmd += ["--model", model]
    env = {**os.environ, "PYTHONUTF8": "1"}
    start = time.time()
    proc = subprocess.run(cmd, input=None if as_argument else prompt, capture_output=True,
                          text=True, encoding="utf-8", cwd=cwd, env=env, timeout=timeout)
    seconds = round(time.time() - start, 1)
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"text": "", "seconds": seconds, "tokens": {}, "cost": 0, "turns": 0,
                "error": (proc.stderr or proc.stdout)[-500:]}
    return {"text": raw.get("result", ""), "seconds": seconds, "tokens": _tokens(raw),
            "cost": raw.get("total_cost_usd", 0), "turns": raw.get("num_turns", 0),
            "error": raw.get("result") if raw.get("is_error") else None}


_NEUTRAL = Path(tempfile.gettempdir()) / "veritas-eval-neutral"
NO_TOOLS = ["--tools", "", "--strict-mcp-config"]


def answer_a(q: dict) -> dict:
    _NEUTRAL.mkdir(exist_ok=True)
    return call_llm(PROMPT_A.format(question=q["question"]), cwd=_NEUTRAL, args=NO_TOOLS)


def retrieve_context(question: str, k: int = 5) -> tuple[str, list[str], float]:
    from kg.db import get_driver
    from kg.graph_read import search_chunks
    start = time.time()
    with get_driver() as driver:
        hits = search_chunks(driver, question, k=k)
    blocks = [f"[{h['chunk_id']}] ({h['file']}, с. {h['page']}–{h['page_end']})\n{h['text']}" for h in hits]
    return "\n\n---\n\n".join(blocks), [h["chunk_id"] for h in hits], time.time() - start


def answer_b(q: dict) -> dict:
    _NEUTRAL.mkdir(exist_ok=True)
    context, ids, retrieval = retrieve_context(q["question"])
    result = call_llm(PROMPT_B.format(context=context, question=q["question"]),
                      cwd=_NEUTRAL, args=NO_TOOLS)
    result["seconds"] = round(result["seconds"] + retrieval, 1)
    result["retrieved"] = ids
    return result


def answer_c(q: dict) -> dict:
    args = ["--tools", "Agent,Skill,ToolSearch", "--allowedTools", f"{MCP_TOOLS},Agent,Skill,ToolSearch"]
    return call_llm(f"/answer-with-sources {q['question']}", cwd=config.ROOT, args=args,
                    as_argument=True)


ANSWERERS = {"A": answer_a, "B": answer_b, "C": answer_c}


# ---------- етапи ----------

def run_dir(day: str | None = None) -> Path:
    return RUNS / (day or date.today().isoformat())


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def answer_all(configs=CONFIGS, day=None, workers: int = 3, only: set[str] | None = None) -> None:
    """Відповіді всіх конфігурацій. Готові (без помилки) пропускаються — можна продовжувати."""
    out = run_dir(day)
    jobs = []
    for q in load_questions():
        if only and q["id"] not in only:
            continue
        for cfg in configs:
            path = out / "answers" / cfg / f"{q['id']}.json"
            if path.exists() and not _load(path).get("error"):
                continue
            jobs.append((cfg, q, path))

    def work(job):
        cfg, q, path = job
        result = ANSWERERS[cfg](q)
        _save(path, {"id": q["id"], "config": cfg, **result})
        print(f"{cfg} {q['id']}: {result['seconds']} с{' ПОМИЛКА' if result.get('error') else ''}", flush=True)

    print(f"відповідей до отримання: {len(jobs)}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, jobs))


def judge_all(day=None, workers: int = 4, seed: int = 7, model: str | None = None) -> None:
    """Сліпа оцінка + перевірка цитат. Порядок перемішано, назва конфігурації не передається."""
    load_dotenv(config.ROOT / ".env")
    model = model or os.environ.get("JUDGE_MODEL") or None
    out = run_dir(day)
    questions = {q["id"]: q for q in load_questions()}
    chunks = chunk_index()
    known = set(chunks)
    _NEUTRAL.mkdir(exist_ok=True)
    jobs = []
    for path in sorted((out / "answers").glob("*/*.json")):
        ans = _load(path)
        if ans.get("error") or ans["id"] not in questions:
            continue
        target = out / "judged" / ans["config"] / path.name
        if not target.exists():
            jobs.append((ans, target))
    random.Random(seed).shuffle(jobs)

    def work(job):
        ans, target = job
        q = questions[ans["id"]]
        verdict = parse_json(call_llm(PROMPT_JUDGE.format(
            question=q["question"], reference=q["reference"], qtype=q["type"],
            answer=answer_core(ans["text"]) or "(порожньо)"), cwd=_NEUTRAL, args=NO_TOOLS,
            model=model)["text"])
        result = {"id": ans["id"], "config": ans["config"], "judge": verdict}
        claims = claims_with_citations(ans["text"], known)
        if claims:
            ids = sorted({i for _, cids in claims for i in cids})
            listing = "\n".join(f"{n}. {c} [{', '.join(cids)}]" for n, (c, cids) in enumerate(claims, 1))
            texts = "\n\n".join(f"[{i}]\n{chunks[i]['text']}" for i in ids)
            cites = parse_json(call_llm(PROMPT_CITES.format(claims=listing, chunks=texts),
                                        cwd=_NEUTRAL, args=NO_TOOLS, model=model)["text"])
            result["citations"] = {"total": len(claims),
                                   "supported": sum(c.get("verdict") == "supported" for c in cites),
                                   "partially": sum(c.get("verdict") == "partially" for c in cites)}
        _save(target, result)
        print(f"оцінено {ans['config']} {ans['id']}: {verdict.get('correct')}", flush=True)

    print(f"оцінок до отримання: {len(jobs)}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, jobs))


# ---------- метрики і звіт ----------

def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def _mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def compute_metrics(questions: list[dict], answers: dict, judged: dict) -> dict:
    """answers/judged: {(config, qid): dict}. Повертає метрики за конфігураціями."""
    qtype = {q["id"]: q["type"] for q in questions}
    metrics = {}
    for cfg in CONFIGS:
        keys = [k for k in judged if k[0] == cfg]
        if not keys:
            continue
        rows = [(qtype[k[1]], judged[k]["judge"], answers.get(k, {}), judged[k].get("citations"))
                for k in keys]
        answerable = [j for t, j, _, _ in rows if t != "unanswerable"]
        unanswerable = [j for t, j, _, _ in rows if t == "unanswerable"]
        by_type = {t: _mean(float(j["correct"]) for tt, j, _, _ in rows if tt == t)
                   for t in ("factual", "multihop", "unanswerable")}
        cites = [c for *_, c in rows if c]
        conf_rows = [(parse_confidence(a.get("text", "")), float(j["correct"])) for _, j, a, _ in rows]
        hi = [c for p, c in conf_rows if p is not None and p >= 0.8]
        lo = [c for p, c in conf_rows if p is not None and p < 0.8]
        changed = [red_team_changed(a.get("text", "")) for _, _, a, _ in rows]
        changed = [c for c in changed if c is not None]
        secs = [a["seconds"] for _, _, a, _ in rows if a.get("seconds")]
        toks = [sum(a["tokens"].values()) for _, _, a, _ in rows if a.get("tokens")]
        out_toks = [a["tokens"].get("output", 0) for _, _, a, _ in rows if a.get("tokens")]
        metrics[cfg] = {
            "n": len(rows),
            "accuracy": _mean(float(j["correct"]) for j in answerable),
            "accuracy_all": _mean(float(j["correct"]) for _, j, _, _ in rows),
            "by_type": by_type,
            "citations": (sum(c["supported"] for c in cites) / sum(c["total"] for c in cites)
                          if cites and sum(c["total"] for c in cites) else None),
            "hallucination": _mean(float(bool(j.get("hallucinated")) and not j.get("abstained"))
                                   for j in unanswerable),
            "false_abstain": _mean(float(bool(j.get("abstained"))) for j in answerable),
            "acc_conf_hi": _mean(hi), "acc_conf_lo": _mean(lo), "n_hi": len(hi), "n_lo": len(lo),
            "red_team": _mean(float(c) for c in changed) if changed else None,
            "latency_median": statistics.median(secs) if secs else None,
            "latency_mean": _mean(secs),
            "tokens_median": statistics.median(toks) if toks else None,
            "output_tokens_median": statistics.median(out_toks) if out_toks else None,
        }
    return metrics


def _collect(day=None) -> tuple[list[dict], dict, dict]:
    out = run_dir(day)
    answers = {(p.parent.name, p.stem): _load(p) for p in (out / "answers").glob("*/*.json")}
    judged = {(p.parent.name, p.stem): _load(p) for p in (out / "judged").glob("*/*.json")}
    return load_questions(), answers, judged


def error_examples(questions, answers, judged, per_config: int = 3) -> dict[str, list[dict]]:
    """Найгірші відповіді кожної конфігурації (correct < 1) для розділу «Приклади помилок»."""
    qs = {q["id"]: q for q in questions}
    result = {}
    for cfg in CONFIGS:
        bad = sorted((k for k in judged if k[0] == cfg and float(judged[k]["judge"]["correct"]) < 1),
                     key=lambda k: (float(judged[k]["judge"]["correct"]), k[1]))
        result[cfg] = [{"id": k[1], "question": qs[k[1]]["question"], "type": qs[k[1]]["type"],
                        "reference": qs[k[1]]["reference"],
                        "answer": answer_core(answers[k]["text"])[:400],
                        "reason": judged[k]["judge"].get("reason", "")} for k in bad[:per_config]]
    return result


CONFIG_NAMES = {"A": "A: модель без джерел", "B": "B: RAG по фрагментах", "C": "C: граф + перевірка"}


def render_report(metrics: dict, examples: dict, day: str, n_questions: int) -> str:
    cfgs = [c for c in CONFIGS if c in metrics]
    head = "| Метрика | " + " | ".join(CONFIG_NAMES[c] for c in cfgs) + " |\n|---|" + "---|" * len(cfgs)

    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(metrics[c]) for c in cfgs) + " |"

    num = lambda x, f="{:.0f}": "—" if x is None else f.format(x)
    lines = [
        "# Звіт оцінювання", "",
        f"Прогін {day}: {n_questions} питань (`eval/questions.yaml`), конфігурації {', '.join(cfgs)}. "
        "Сирі відповіді — `eval/runs/<дата>/` (не в репозиторії).", "",
        "## Головна таблиця", "", head,
        row("Точність на питаннях з відповіддю (30)", lambda m: _pct(m["accuracy"])),
        row("— фактичні (15)", lambda m: _pct(m["by_type"]["factual"])),
        row("— багатокрокові (15)", lambda m: _pct(m["by_type"]["multihop"])),
        row("Правильна відмова на «неможливих» (10)", lambda m: _pct(m["by_type"]["unanswerable"])),
        row("Частка галюцинацій на «неможливих»", lambda m: _pct(m["hallucination"])),
        row("Хибні відмови на питаннях з відповіддю", lambda m: _pct(m["false_abstain"])),
        row("Правильність цитат (supported / усі)", lambda m: _pct(m["citations"])),
        row("Точність при впевненості ≥0,8", lambda m: f"{_pct(m['acc_conf_hi'])} (n={m['n_hi']})"),
        row("Точність при впевненості <0,8", lambda m: f"{_pct(m['acc_conf_lo'])} (n={m['n_lo']})"),
        row("Вплив red-team (змінив відповідь)", lambda m: _pct(m["red_team"])),
        row("Затримка, медіана, с", lambda m: num(m["latency_median"])),
        row("Токени на відповідь, медіана (усі, з кешем)", lambda m: num(m["tokens_median"], "{:,.0f}")),
        row("Вихідні токени, медіана", lambda m: num(m["output_tokens_median"], "{:,.0f}")),
        "",
        "Точність: суддя ставить 1 / 0,5 / 0 порівнянням з еталоном; число в таблиці — середнє.",
        "Правильність цитат рахується лише для B і C: окремий виклик перевіряє кожне твердження з [chunk_id] "
        "проти тексту цитованих фрагментів.",
        "",
        "## Приклади помилок", "",
    ]
    for cfg in cfgs:
        lines += [f"### {CONFIG_NAMES[cfg]}", ""]
        if not examples.get(cfg):
            lines += ["Помилок немає.", ""]
        for ex in examples.get(cfg, []):
            lines += [f"**{ex['id']}** ({ex['type']}): {ex['question']}", "",
                      f"- еталон: {ex['reference']}", f"- відповідь: {ex['answer']}",
                      f"- суддя: {ex['reason']}", ""]
    return "\n".join(lines)


MANUAL = EVAL / "manual_check.md"


def manual_sample(questions, answers, judged, n: int = 10, seed: int = 11) -> str:
    """10 випадкових оцінок судді для ручної перевірки (конфігурація прихована)."""
    qs = {q["id"]: q for q in questions}
    keys = sorted(judged)
    picked = random.Random(seed).sample(keys, min(n, len(keys)))
    lines = ["# Ручна перевірка 10 оцінок судді", "",
             "Поставте свою оцінку (1 / 0,5 / 0) у рядку «людина» і порівняйте з суддею. "
             "Конфігурацію навмисно не показано.", ""]
    for i, k in enumerate(picked, 1):
        q = qs[k[1]]
        lines += [f"## {i}. {k[1]} ({q['type']})", "", f"**Питання:** {q['question']}", "",
                  f"**Еталон:** {q['reference']}", "",
                  f"**Відповідь:** {answer_core(answers[k]['text'])}", "",
                  f"**Суддя:** {judged[k]['judge'].get('correct')} — {judged[k]['judge'].get('reason', '')}", "",
                  "**Людина:** ", ""]
    return "\n".join(lines)


def report(day=None) -> str:
    questions, answers, judged = _collect(day)
    metrics = compute_metrics(questions, answers, judged)
    day = day or date.today().isoformat()
    text = render_report(metrics, error_examples(questions, answers, judged), day, len(questions))
    _save(run_dir(day) / "metrics.json", metrics)
    if REPORT.exists():   # ручний розділ «## Аналіз» переживає перегенерацію таблиць
        old = REPORT.read_text(encoding="utf-8")
        if "\n## Аналіз" in old:
            text += "\n\n## Аналіз" + old.split("\n## Аналіз", 1)[1].rstrip("\n")
    REPORT.write_text(text + "\n", encoding="utf-8")
    if not MANUAL.exists():   # не перезаписувати, якщо людина вже почала перевірку
        MANUAL.write_text(manual_sample(questions, answers, judged) + "\n", encoding="utf-8")
    return text
