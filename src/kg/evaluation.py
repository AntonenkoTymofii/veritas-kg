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
CONFIGS = ("A", "B0", "B", "C", "D")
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


B_MODEL = "intfloat/multilingual-e5-large"   # обрано за recall@k (див. kg.retrieval і звіт)
B_WINDOW = 120                                # слів у вікні; оцінка фрагмента — найкраще вікно
B_TOP_K = 10


def retrieve_context(question: str, k: int = B_TOP_K) -> tuple[str, list[str], float]:
    """Контекст для B: k фрагментів з індексу вікон (kg.retrieval), повним текстом."""
    from kg.retrieval import build_index
    start = time.time()
    chunks = chunk_index()
    hits = build_index(B_MODEL, B_WINDOW).search(question, k)
    blocks = [f"[{cid}] ({chunks[cid]['file']}, с. {chunks[cid]['page']}–{chunks[cid]['page_end']})\n"
              f"{chunks[cid]['text']}" for cid, _ in hits]
    return "\n\n---\n\n".join(blocks), [cid for cid, _ in hits], time.time() - start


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


CHUNK_TOOLS = "mcp__veritas-chunks__search_chunks,mcp__veritas-chunks__get_source"


def answer_d(q: dict) -> dict:
    """D: той самий агентний цикл з перевіркою, але лише пошук по фрагментах (без графа).

    D_MCP_CONFIG у .env — JSON-конфіг MCP лише з сервером kg.mcp_chunks."""
    load_dotenv(config.ROOT / ".env")
    mcp_config = os.environ.get("D_MCP_CONFIG")
    if not mcp_config:
        raise RuntimeError("Задайте D_MCP_CONFIG у .env: MCP-конфіг з сервером kg.mcp_chunks")
    args = ["--tools", "Agent,Skill,ToolSearch", "--mcp-config", mcp_config, "--strict-mcp-config",
            "--allowedTools", f"{CHUNK_TOOLS},Agent,Skill,ToolSearch"]
    return call_llm(f"/answer-from-chunks {q['question']}", cwd=config.ROOT, args=args,
                    as_argument=True)


ANSWERERS = {"A": answer_a, "B": answer_b, "C": answer_c, "D": answer_d}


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
    if any(cfg == "B" for cfg, _, _ in jobs):     # індекс B будується один раз, до потоків
        from kg.retrieval import build_index
        build_index(B_MODEL, B_WINDOW)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, jobs))


PANEL = EVAL / "panel"


def apply_reference_panel(path: Path = QUESTIONS, decisions_path: Path | None = None) -> dict:
    """Переносить рішення арбітра панелі еталонів у questions.yaml.

    reference ← еталон панелі (попередній зберігається в reference_draft), panel ← accepted /
    arbitrated / disputed. Чи є відповідь у матеріалах, вирішує панель: якщо її вердикт
    не збігається з типом питання, тип змінюється, а старий лишається в type_original."""
    decisions_path = decisions_path or PANEL / "refs" / "arbiter.yaml"
    decisions = {d["id"]: d for d in yaml.safe_load(decisions_path.read_text(encoding="utf-8"))["decisions"]}
    text = path.read_text(encoding="utf-8")
    header = [line for line in text.splitlines() if line.startswith("#")]
    data = yaml.safe_load(text)
    stats = {"accepted": 0, "arbitrated": 0, "disputed": 0, "type_changed": []}
    for q in data["questions"]:
        d = decisions.get(q["id"])
        if not d:
            continue
        q.setdefault("reference_draft", q["reference"])
        q.setdefault("type_original", q["type"])
        q["reference"] = d["reference"]
        q["panel"] = d["decision"]
        q["panel_agreeing"] = len(d.get("agreeing") or [])
        q["panel_rationale"] = d.get("rationale", "")
        original = q["type_original"]
        if not d["answerable"]:
            q["type"] = "unanswerable"
        elif original == "unanswerable":
            q["type"] = "multihop" if q.get("interdisciplinary") else "factual"
        else:
            q["type"] = original
        if q["type"] != original:
            stats["type_changed"].append(q["id"])
        known = {(s.get("file"), s.get("page")) for s in q.get("sources") or []}
        for s in d.get("sources") or []:
            if d["answerable"] and (s.get("file"), s.get("page")) not in known:
                q.setdefault("sources", []).append({"file": s.get("file"), "page": s.get("page")})
        q["checked"] = d["decision"] != "disputed"
        stats[d["decision"]] += 1
    path.write_text("\n".join(header) + "\n" + yaml.safe_dump(data, allow_unicode=True, sort_keys=False,
                                                               width=120), encoding="utf-8")
    return stats


def judge_models() -> list[str]:
    """Моделі суддів з JUDGE_MODELS у .env (через кому). Суддям даються нейтральні id j1, j2, …"""
    load_dotenv(config.ROOT / ".env")
    models = [m.strip() for m in os.environ.get("JUDGE_MODELS", "").split(",") if m.strip()]
    return models or [os.environ.get("JUDGE_MODEL") or ""]


def majority(verdicts: list[dict]) -> dict:
    """Фінальна оцінка панелі: більшість за correct (якщо всі різні — медіана), булеві — більшістю."""
    scores = [float(v.get("correct", 0)) for v in verdicts]
    counts = {s: scores.count(s) for s in set(scores)}
    best = max(counts.values())
    correct = (max(counts, key=counts.get) if best * 2 > len(scores)
               else statistics.median(scores))
    vote = lambda key: sum(bool(v.get(key)) for v in verdicts) * 2 > len(verdicts)
    return {"correct": correct, "abstained": vote("abstained"), "hallucinated": vote("hallucinated"),
            "agreement": best / len(scores)}


def fleiss_kappa(ratings: list[list], categories=(0.0, 0.5, 1.0)) -> float | None:
    """Fleiss' kappa: ratings — для кожного об'єкта список оцінок усіх суддів (однакова кількість)."""
    ratings = [r for r in ratings if r]
    if not ratings:
        return None
    n = len(ratings[0])
    table = [[sum(1 for x in r if float(x) == c) for c in categories] for r in ratings]
    p_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in table]
    p_bar = sum(p_i) / len(p_i)
    p_j = [sum(row[j] for row in table) / (len(table) * n) for j in range(len(categories))]
    p_e = sum(p * p for p in p_j)
    return None if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def _judge_one(q: dict, ans: dict, model: str) -> dict:
    raw = call_llm(PROMPT_JUDGE.format(
        question=q["question"], reference=q["reference"], qtype=q["type"],
        answer=answer_core(ans["text"]) or "(порожньо)"), cwd=_NEUTRAL, args=NO_TOOLS, model=model or None)
    return {"raw": raw["text"], "verdict": parse_json(raw["text"])}


def answer_tag(ans: dict) -> str:
    """Хеш відповіді: ключ кешу вердиктів суддів (замість назви конфігурації в іменах файлів)."""
    import hashlib
    return hashlib.sha1(f"{ans['config']}|{ans['id']}|{ans['text']}".encode()).hexdigest()[:10]


def judged_path(out: Path, answer_path: Path) -> Path:
    """Куди писати оцінку: конфігурація — це папка відповіді, а не поле config у файлі
    (після перейменування B → B0 поле лишилося старим, і оцінки B0 перезаписали B)."""
    return out / "judged" / answer_path.parent.name / answer_path.name


def judge_all(day=None, workers: int = 4, seed: int = 7) -> None:
    """Панель сліпих суддів (різні моделі) + перевірка цитат.

    Суддя бачить лише питання, еталон і відповідь без ознак конфігурації; завдання перемішано.
    Сирі відповіді кожного судді — eval/panel/judges/<qid>/<answer_hash>-<jN>.json
    (хеш замість назви конфігурації, відповідність — у eval/runs)."""
    models = judge_models()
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
        target = judged_path(out, path)
        if target.exists() and len(_load(target).get("judges", [])) == len(models)                 and _load(target).get("answer") == answer_tag(ans):
            continue
        jobs.append((ans, target))
    random.Random(seed).shuffle(jobs)

    def work(job):
        ans, target = job
        q = questions[ans["id"]]
        tag = answer_tag(ans)
        verdicts = []
        for n, model in enumerate(models, 1):
            raw_path = PANEL / "judges" / ans["id"] / f"{tag}-j{n}.json"
            if raw_path.exists():
                verdicts.append(_load(raw_path)["verdict"])
                continue
            one = _judge_one(q, ans, model)
            _save(raw_path, {"question": q["id"], "answer": tag, "judge": f"j{n}", **one})
            verdicts.append(one["verdict"])
        result = {"id": ans["id"], "config": target.parent.name, "answer": tag,
                  "judges": verdicts, "judge": majority(verdicts)}
        claims = claims_with_citations(ans["text"], known)
        if claims:
            ids = sorted({i for _, cids in claims for i in cids})
            listing = "\n".join(f"{n}. {c} [{', '.join(cids)}]" for n, (c, cids) in enumerate(claims, 1))
            texts = "\n\n".join(f"[{i}]\n{chunks[i]['text']}" for i in ids)
            cites = parse_json(call_llm(PROMPT_CITES.format(claims=listing, chunks=texts),
                                        cwd=_NEUTRAL, args=NO_TOOLS, model=models[0] or None)["text"])
            result["citations"] = {"total": len(claims),
                                   "supported": sum(c.get("verdict") == "supported" for c in cites),
                                   "partially": sum(c.get("verdict") == "partially" for c in cites)}
        _save(target, result)
        print(f"оцінено {ans['config']} {ans['id']}: {[v.get('correct') for v in verdicts]}", flush=True)

    print(f"оцінок до отримання: {len(jobs)} × {len(models)} суддів")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(work, j) for j in jobs]:
            try:
                future.result()
            except Exception as e:     # одна зламана відповідь судді не зупиняє прогін
                print(f"ПОМИЛКА оцінювання: {e}", flush=True)


# ---------- метрики і звіт ----------

def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def _mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 1, alpha: float = 0.05):
    """95% довірчий інтервал середнього (перцентильний бутстреп по питаннях)."""
    values = list(values)
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def active_questions(questions: list[dict]) -> list[dict]:
    """Питання для основних метрик: без тих, де панель еталонів не дійшла згоди (disputed)."""
    return [q for q in questions if q.get("panel") != "disputed"]


def is_base(q: dict) -> bool:
    """Основний набір (50 питань); складні питання (hard: true) рахуються окремо."""
    return not q.get("hard")


def is_hard(q: dict) -> bool:
    return bool(q.get("hard"))


def compute_metrics(questions: list[dict], answers: dict, judged: dict, select=is_base) -> dict:
    """answers/judged: {(config, qid): dict}. Повертає метрики за конфігураціями (з 95% CI).

    select — які питання враховувати (за замовчуванням основний набір без складних)."""
    qs = {q["id"]: q for q in active_questions(questions) if select(q)}
    metrics = {}
    for cfg in CONFIGS:
        keys = sorted(k for k in judged if k[0] == cfg and k[1] in qs)
        if not keys:
            continue
        rows = [(qs[k[1]], judged[k]["judge"], answers.get(k, {}), judged[k].get("citations"))
                for k in keys]
        score = lambda j: float(j["correct"])
        answerable = [j for q, j, _, _ in rows if q["type"] != "unanswerable"]
        unanswerable = [j for q, j, _, _ in rows if q["type"] == "unanswerable"]
        groups = {t: [score(j) for q, j, _, _ in rows if q["type"] == t]
                  for t in ("factual", "multihop", "unanswerable")}
        groups["interdisciplinary"] = [score(j) for q, j, _, _ in rows if q.get("interdisciplinary")]
        groups["paraphrased"] = [score(j) for q, j, _, _ in rows if q.get("paraphrased")]
        groups["new"] = [score(j) for q, j, _, _ in rows if q.get("author")]   # 10 питань незалежного автора
        for cat in ("aggregation", "chain", "dependency"):                     # категорії складних питань
            groups[cat] = [score(j) for q, j, _, _ in rows if q.get("category") == cat]
        halluc = [float(bool(j.get("hallucinated")) and not j.get("abstained")) for j in unanswerable]
        false_abstain = [float(bool(j.get("abstained"))) for j in answerable]
        cites = [c for *_, c in rows if c]
        conf_rows = [(parse_confidence(a.get("text", "")), score(j)) for _, j, a, _ in rows]
        hi = [c for p, c in conf_rows if p is not None and p >= 0.8]
        lo = [c for p, c in conf_rows if p is not None and p < 0.8]
        changed = [red_team_changed(a.get("text", "")) for _, _, a, _ in rows]
        changed = [c for c in changed if c is not None]
        secs = [a["seconds"] for _, _, a, _ in rows if a.get("seconds")]
        toks = [sum(a["tokens"].values()) for _, _, a, _ in rows if a.get("tokens")]
        out_toks = [a["tokens"].get("output", 0) for _, _, a, _ in rows if a.get("tokens")]
        acc = [score(j) for j in answerable]
        metrics[cfg] = {
            "n": len(rows), "n_answerable": len(acc),
            "n_by_type": {t: len(v) for t, v in groups.items()},
            "accuracy": _mean(acc),
            "accuracy_all": _mean(score(j) for _, j, _, _ in rows),
            "by_type": {t: _mean(v) for t, v in groups.items()},
            "citations": (sum(c["supported"] for c in cites) / sum(c["total"] for c in cites)
                          if cites and sum(c["total"] for c in cites) else None),
            "hallucination": _mean(halluc),
            "false_abstain": _mean(false_abstain),
            "acc_conf_hi": _mean(hi), "acc_conf_lo": _mean(lo), "n_hi": len(hi), "n_lo": len(lo),
            "red_team": _mean(float(c) for c in changed) if changed else None,
            "latency_median": statistics.median(secs) if secs else None,
            "latency_mean": _mean(secs),
            "tokens_median": statistics.median(toks) if toks else None,
            "output_tokens_median": statistics.median(out_toks) if out_toks else None,
            "ci": {"accuracy": bootstrap_ci(acc), "hallucination": bootstrap_ci(halluc),
                   "false_abstain": bootstrap_ci(false_abstain),
                   **{t: bootstrap_ci(v) for t, v in groups.items()}},
        }
    return metrics


def paired_difference(questions, judged, a: str, b: str, select=is_base) -> dict | None:
    """Різниця точності a − b на спільних питаннях з відповіддю, з 95% CI (парний бутстреп)."""
    ids = [q["id"] for q in active_questions(questions) if q["type"] != "unanswerable" and select(q)
           and (a, q["id"]) in judged and (b, q["id"]) in judged]
    if not ids:
        return None
    diffs = [float(judged[(a, i)]["judge"]["correct"]) - float(judged[(b, i)]["judge"]["correct"])
             for i in ids]
    return {"n": len(ids), "diff": _mean(diffs), "ci": bootstrap_ci(diffs)}


def significance(name: str, pair: dict | None) -> str:
    """Висновок за довірчим інтервалом: якщо 95% CI різниці містить 0 — різниця незначуща."""
    if not pair or not pair.get("ci"):
        return "—"
    lo, hi = pair["ci"]
    if lo <= 0 <= hi:
        return "статистично незначуща різниця (95% CI містить 0)"
    better = name.split(" − ")[0] if lo > 0 else name.split(" − ")[1]
    return f"статистично значуща перевага {better}"


def judge_agreement(questions, judged) -> dict:
    """Fleiss' kappa суддів за оцінкою correct (загалом і за конфігураціями)."""
    qs = {q["id"] for q in active_questions(questions)}
    items = {k: [v.get("correct") for v in j.get("judges", [])] for k, j in judged.items() if k[1] in qs}
    items = {k: r for k, r in items.items() if len(r) >= 2}
    if not items:
        return {}
    unanimous = sum(len(set(map(float, r))) == 1 for r in items.values())
    return {"judges": len(next(iter(items.values()))), "items": len(items),
            "kappa": fleiss_kappa(list(items.values())), "unanimous": unanimous / len(items),
            "by_config": {c: fleiss_kappa([r for k, r in items.items() if k[0] == c]) for c in CONFIGS
                          if any(k[0] == c for k in items)}}


def source_chunks(q: dict, chunks: dict[str, dict]) -> list[str]:
    """chunk_id джерел питання: прямо з sources або за файлом і сторінкою."""
    ids = []
    for src in q.get("sources") or []:
        if src.get("chunk_id"):
            ids.append(src["chunk_id"])
            continue
        stem = Path(str(src.get("file", ""))).stem
        page = int(str(src.get("page", "0")).split("-")[0] or 0)
        ids += [cid for cid, c in chunks.items()
                if Path(c["file"]).stem == stem and c["page"] <= page <= c["page_end"]]
    return sorted(set(ids))


def coverage_and_b_audit(questions, answers, judged, chunks: dict[str, dict],
                         extracted_dir: Path = config.EXTRACTED, cfg: str = "B") -> dict:
    """Покриття: чи з фрагментів-джерел питань щось витягнуто в граф.
    Аудит B: чи потрапив фрагмент-джерело в 5 знайдених; помилки B — пропуск пошуку чи генерації."""
    with_entities = set()
    for path in extracted_dir.glob("*.json"):
        if json.loads(path.read_text(encoding="utf-8")).get("entities"):
            with_entities.add(path.stem)
    rows = []
    for q in active_questions(questions):
        if q["type"] == "unanswerable" or not is_base(q) or (cfg, q["id"]) not in answers:
            continue
        src = source_chunks(q, chunks)
        b = answers.get((cfg, q["id"]), {})
        retrieved = set(b.get("retrieved") or [])
        jb = judged.get((cfg, q["id"]), {}).get("judge")
        rows.append({"id": q["id"], "sources": src,
                     "covered": bool(src) and all(s in with_entities for s in src),
                     "b_hit": bool(retrieved & set(src)),
                     "b_all": bool(src) and set(src) <= retrieved,
                     "b_correct": None if jb is None else float(jb["correct"])})
    bad = [r for r in rows if r["b_correct"] is not None and r["b_correct"] < 1]
    return {
        "questions": len(rows),
        "covered": _mean(float(r["covered"]) for r in rows),
        "b_recall_any": _mean(float(r["b_hit"]) for r in rows),
        "b_recall_all": _mean(float(r["b_all"]) for r in rows),
        "b_errors": len(bad),
        "b_errors_retrieval": sum(not r["b_all"] for r in bad),
        "b_errors_generation": sum(r["b_all"] for r in bad),
        "uncovered": [r["id"] for r in rows if not r["covered"]],
    }


def _collect(day=None) -> tuple[list[dict], dict, dict]:
    out = run_dir(day)
    answers = {(p.parent.name, p.stem): _load(p) for p in (out / "answers").glob("*/*.json")}
    judged = {(p.parent.name, p.stem): _load(p) for p in (out / "judged").glob("*/*.json")}
    return load_questions(), answers, judged


def _reason(entry: dict) -> str:
    """Пояснення одного із суддів, чия оцінка збігається з фінальною."""
    final = float(entry["judge"]["correct"])
    for v in entry.get("judges", []):
        if float(v.get("correct", -1)) == final:
            return v.get("reason", "")
    return entry["judge"].get("reason", "")


def error_examples(questions, answers, judged, per_config: int = 3) -> dict[str, list[dict]]:
    """Найгірші відповіді кожної конфігурації (correct < 1) для розділу «Приклади помилок»."""
    qs = {q["id"]: q for q in active_questions(questions)}
    result = {}
    for cfg in CONFIGS:
        bad = sorted((k for k in judged if k[0] == cfg and k[1] in qs
                      and float(judged[k]["judge"]["correct"]) < 1),
                     key=lambda k: (float(judged[k]["judge"]["correct"]), k[1]))
        result[cfg] = [{"id": k[1], "question": qs[k[1]]["question"], "type": qs[k[1]]["type"],
                        "reference": qs[k[1]]["reference"],
                        "answer": answer_core(answers[k]["text"])[:400],
                        "reason": _reason(judged[k])} for k in bad[:per_config]]
    return result


CONFIG_NAMES = {"A": "A: модель без джерел", "B0": "B0: наївний RAG (MiniLM, top-5)",
                "B": "B: RAG (e5-large, вікна, top-10)", "C": "C: граф + перевірка",
                "D": "D: агент по фрагментах + перевірка"}


def _ci(m: dict, key: str, value_key: str | None = None) -> str:
    value = m["by_type"].get(key) if value_key == "type" else m.get(key)
    ci = m["ci"].get(key)
    if value is None:
        return "—"
    return _pct(value) + (f" [{_pct(ci[0])}–{_pct(ci[1])}]" if ci else "")


def render_hard(hard: dict) -> list[str]:
    """Окремий розділ для складних питань: точність за категоріями і вартість відповіді."""
    cfgs = [c for c in CONFIGS if c in hard]
    m0 = hard[cfgs[0]]
    nt = m0["n_by_type"]
    num = lambda x, f="{:,.0f}": "—" if x is None else f.format(x)

    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(hard[c]) for c in cfgs) + " |"

    return ["## Складні питання", "",
            f"{m0['n']} питань від окремого незалежного автора (без доступу до графа): агрегація/переліки, "
            "ланцюжки з 3–4 кроків через різні документи, залежності між поняттями. Еталони — та сама панель "
            "з арбітром, судді — та сама панель. Ці питання не входять у головну таблицю.", "",
            "| Метрика | " + " | ".join(CONFIG_NAMES[c] for c in cfgs) + " |", "|---|" + "---|" * len(cfgs),
            row(f"Точність, усі складні ({m0['n_answerable']})", lambda m: _ci(m, "accuracy")),
            row(f"— агрегація / переліки ({nt['aggregation']})", lambda m: _ci(m, "aggregation", "type")),
            row(f"— ланцюжки 3–4 кроки ({nt['chain']})", lambda m: _ci(m, "chain", "type")),
            row(f"— залежності між поняттями ({nt['dependency']})", lambda m: _ci(m, "dependency", "type")),
            row("Хибні відмови", lambda m: _ci(m, "false_abstain")),
            row("Правильність цитат", lambda m: _pct(m["citations"])),
            row("Токени на відповідь, медіана (усі, з кешем)", lambda m: num(m["tokens_median"])),
            row("Вихідні токени на відповідь, медіана", lambda m: num(m["output_tokens_median"])),
            row("Затримка, медіана, с", lambda m: num(m["latency_median"], "{:.0f}")),
            ""]


def render_report(metrics: dict, examples: dict, day: str, questions: list[dict],
                  agreement: dict | None = None, coverage: dict | None = None,
                  pairs: dict | None = None, hard: dict | None = None) -> str:
    cfgs = [c for c in CONFIGS if c in metrics]
    head = "| Метрика | " + " | ".join(CONFIG_NAMES[c] for c in cfgs) + " |\n|---|" + "---|" * len(cfgs)
    any_m = metrics[cfgs[0]]
    nt = any_m["n_by_type"]

    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(metrics[c]) for c in cfgs) + " |"

    num = lambda x, f="{:.0f}": "—" if x is None else f.format(x)
    status = {s: sum(q.get("panel") == s for q in questions) for s in ("accepted", "arbitrated", "disputed")}
    lines = [
        "# Звіт оцінювання", "",
        f"Прогін {day}: {len(questions)} питань (`eval/questions.yaml`), з них у метриках "
        f"{len(active_questions(questions))} (без {status['disputed']} disputed). "
        f"Конфігурації {', '.join(cfgs)}. Сирі відповіді систем — `eval/runs/<дата>/` (не в репозиторії), "
        "сирі відповіді панелі — `eval/panel/`.", "",
        "## Головна таблиця (основний набір)", "",
        "У квадратних дужках — 95% довірчий інтервал (бутстреп по питаннях, 2000 вибірок).", "", head,
        row(f"Точність на питаннях з відповіддю ({any_m['n_answerable']})", lambda m: _ci(m, "accuracy")),
        row(f"— фактичні ({nt['factual']})", lambda m: _ci(m, "factual", "type")),
        row(f"— багатокрокові ({nt['multihop']})", lambda m: _ci(m, "multihop", "type")),
        row(f"— міждисциплінарні ({nt['interdisciplinary']})", lambda m: _ci(m, "interdisciplinary", "type")),
        row(f"— перефразовані ({nt['paraphrased']})", lambda m: _ci(m, "paraphrased", "type")),
        row(f"Нові питання незалежного автора, усі типи ({nt['new']})", lambda m: _ci(m, "new", "type")),
        row(f"Правильна відмова на «неможливих» ({nt['unanswerable']})", lambda m: _ci(m, "unanswerable", "type")),
        row("Частка галюцинацій на «неможливих»", lambda m: _ci(m, "hallucination")),
        row("Хибні відмови на питаннях з відповіддю", lambda m: _ci(m, "false_abstain")),
        row("Правильність цитат (supported / усі)", lambda m: _pct(m["citations"])),
        row("Точність при впевненості ≥0,8", lambda m: f"{_pct(m['acc_conf_hi'])} (n={m['n_hi']})"),
        row("Точність при впевненості <0,8", lambda m: f"{_pct(m['acc_conf_lo'])} (n={m['n_lo']})"),
        row("Вплив red-team (змінив відповідь)", lambda m: _pct(m["red_team"])),
        row("Затримка, медіана, с", lambda m: num(m["latency_median"])),
        row("Токени на відповідь, медіана (усі, з кешем)", lambda m: num(m["tokens_median"], "{:,.0f}")),
        row("Вихідні токени, медіана", lambda m: num(m["output_tokens_median"], "{:,.0f}")),
        "",
        "Точність: кожну відповідь сліпо оцінюють 3 судді (1 / 0,5 / 0 порівнянням з еталоном), фінальна "
        "оцінка — більшість (якщо всі три різні — медіана); у таблиці — середнє. Правильність цитат — лише для "
        "B0, B, C, D: окремий виклик перевіряє кожне твердження з [chunk_id] проти тексту цитованих фрагментів.",
        "",
    ]
    if hard:
        lines += render_hard(hard)
    if pairs:
        lines += ["## Парні порівняння (точність на питаннях з відповіддю)", "",
                  "Висновок формулюється за 95% довірчим інтервалом різниці: якщо інтервал містить 0, "
                  "різниця статистично незначуща.", "",
                  "| Порівняння | Набір | n | Різниця | 95% CI | Висновок |", "|---|---|---|---|---|---|"]
        for (name, subset), p in pairs.items():
            if p:
                lines.append(f"| {name} | {subset} | {p['n']} | {100 * p['diff']:+.0f} п.п. | "
                             f"[{100 * p['ci'][0]:+.0f}; {100 * p['ci'][1]:+.0f}] | {significance(name, p)} |")
        lines += ["", "C − D ізолює внесок графа: обидві конфігурації мають той самий агентний цикл з "
                  "verifier і адвокатом диявола, різниця лише в інструментах пошуку.", ""]
    if agreement:
        by_cfg = ", ".join(f"{c}: {num(k, '{:.2f}')}" for c, k in agreement["by_config"].items())
        lines += ["## Згода суддів", "",
                  f"Fleiss' kappa = **{num(agreement['kappa'], '{:.2f}')}** ({agreement['judges']} судді, "
                  f"{agreement['items']} відповідей, категорії 0 / 0,5 / 1); одностайних оцінок — "
                  f"{_pct(agreement['unanimous'])}. За конфігураціями: {by_cfg}.", ""]
    if coverage:
        first = next(iter(coverage.values()))
        lines += ["## Покриття графа і аудит пошуку B", "",
                  f"Питань з відповіддю: {first['questions']}. Усі фрагменти-джерела мають витягнуті сутності: "
                  f"{_pct(first['covered'])}"
                  + (f" (не покрито: {', '.join(first['uncovered'])})" if first["uncovered"] else "") + ".", "",
                  "| | recall: хоча б одне джерело | recall: усі джерела | помилок (оцінка < 1) | "
                  "з них пошук не знайшов усіх джерел | джерела знайдено, відповідь хибна |",
                  "|---|---|---|---|---|---|"]
        for c, cov in coverage.items():
            lines.append(f"| {CONFIG_NAMES[c]} | {_pct(cov['b_recall_any'])} | {_pct(cov['b_recall_all'])} | "
                         f"{cov['b_errors']} | {cov['b_errors_retrieval']} | {cov['b_errors_generation']} |")
        lines.append("")
    lines += ["## Приклади помилок", ""]
    for cfg in cfgs:
        lines += [f"### {CONFIG_NAMES[cfg]}", ""]
        if not examples.get(cfg):
            lines += ["Помилок немає.", ""]
        for ex in examples.get(cfg, []):
            lines += [f"**{ex['id']}** ({ex['type']}): {ex['question']}", "",
                      f"- еталон: {ex['reference']}", f"- відповідь: {ex['answer']}",
                      f"- суддя: {ex['reason']}", ""]
    return "\n".join(lines)


def report(day=None) -> str:
    questions, answers, judged = _collect(day)
    metrics = compute_metrics(questions, answers, judged)
    day = day or date.today().isoformat()
    hard = compute_metrics(questions, answers, judged, select=is_hard)
    subsets = {"основний": is_base, "складні": is_hard, "усі": lambda q: True}
    pairs = {}
    for a, b in (("C", "D"), ("C", "B"), ("D", "B"), ("B", "B0"), ("B", "A")):
        for subset, select in subsets.items():
            if subset == "основний" or {a, b} <= {"B", "C", "D"}:   # складні питання — лише B, C, D
                pairs[(f"{a} − {b}", subset)] = paired_difference(questions, judged, a, b, select)
    agreement = judge_agreement(questions, judged)
    chunks = chunk_index()
    coverage = {c: coverage_and_b_audit(questions, answers, judged, chunks, cfg=c) for c in ("B0", "B")
                if any(k[0] == c for k in answers)}
    text = render_report(metrics, error_examples(questions, answers, judged), day, questions,
                         agreement, coverage, pairs, hard)
    _save(run_dir(day) / "metrics.json", {"metrics": metrics, "hard": hard,
                                          "pairs": {f"{n} | {s}": p for (n, s), p in pairs.items()},
                                          "agreement": agreement, "coverage": coverage})
    if REPORT.exists():   # ручні розділи від «## Методологія» переживають перегенерацію таблиць
        old = REPORT.read_text(encoding="utf-8")
        for marker in ("\n## Методологія", "\n## Аналіз"):
            if marker in old:
                text += "\n\n" + marker.strip() + old.split(marker, 1)[1].rstrip("\n")
                break
    REPORT.write_text(text + "\n", encoding="utf-8")
    return text
