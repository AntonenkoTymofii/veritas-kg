# Veritas KG

Перевірюваний граф знань навчальних матеріалів (курси ПЗКС, Системи ШІ, ПКВМ, Сталий інноваційний розвиток, Інноваційний менеджмент та інтелектуальна власність).
Документи (PDF/DOCX/ipynb) розбиваються на фрагменти, з кожного фрагмента LLM-екстрактор
витягує поняття, теми, лабораторні та інструменти, а все це завантажується в Neo4j.
**Кожна сутність і кожен зв'язок мають джерело**: файл, сторінку, `chunk_id` і дослівну цитату.
Агент (модель) читає граф через MCP-сервер лише на читання і відповідає на питання з посиланнями,
а окремі агенти-перевіряльники перевіряють ці посилання.

```
data/raw (PDF, DOCX, ipynb)
   │ ingest            → data/chunks/*.jsonl        (фрагменти 400–800 слів зі сторінками)
   │ extract (LLM)     → data/extracted/<id>.json   (сутності + зв'язки + evidence)
   │ validate          → схема з ontology.yaml + перевірка, що кожна цитата є в тексті
   │ resolve           → data/aliases.yaml          (пропозиції злиття дублікатів, вирішує людина)
   │ load              → Neo4j (MERGE, ідемпотентно, ембединги для пошуку)
   ▼
MCP-сервер veritas-kg: search_concepts · get_neighbors · get_source
```

Детально про кожен модуль — [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Сценарій демонстрації —
[docs/DEMO.md](docs/DEMO.md). Результати оцінювання — [eval/report.md](eval/report.md).

---

## 1. Встановлення (один раз)

Потрібні: Python 3.11+, Docker Desktop, для DOCX — Microsoft Word (конвертація DOCX→PDF, щоб
номери сторінок були справжні). Для слайдів, де текст лише картинкою, — Tesseract OCR з українською
мовою (`scoop install tesseract tesseract-languages`; шлях до мовних моделей — `TESSDATA_PREFIX`).
Без Tesseract ingest працює, просто без OCR. Команди нижче — для Git Bash на Windows.

```bash
# 1) віртуальне середовище і залежності
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"

# 2) Neo4j 5 з APOC у Docker (пароль придумайте свій)
docker run -d --name veritas-neo4j --restart unless-stopped \
  -p 7474:7474 -p 7687:7687 -v veritas-neo4j-data:/data \
  -e NEO4J_AUTH=neo4j/<пароль> -e NEO4J_PLUGINS='["apoc"]' neo4j:5.26-community

# 3) налаштування
cp .env.example .env      # впишіть NEO4J_PASSWORD; для оцінювання — LLM_CLI, JUDGE_MODELS, D_MCP_CONFIG
```

Перевірка: `.venv/Scripts/python -m pytest -q` — усі тести мають пройти (інтеграційні тести з
Neo4j пропускаються, якщо база не запущена).

> На Windows завжди запускайте з `PYTHONUTF8=1`, інакше консоль cp1251 падає на кирилиці.
> Далі в прикладах `kg` означає `PYTHONUTF8=1 .venv/Scripts/python -m kg.pipeline`.

Після перезавантаження комп'ютера: відкрийте Docker Desktop (контейнер стартує сам) або
`docker start veritas-neo4j`.

## 2. Документи

1. Покладіть файли в `data/raw/` (папка `data/` не комітиться: тексти лекцій мають авторське право).
2. Пропишіть у `corpus.yaml`, до якого курсу належить кожен файл (шаблони імен), і, за потреби,
   зрозумілу назву для файлів з хеш-іменами (розділ `titles`).
3. Фрагментація:

```bash
kg ingest                 # усі документи
kg ingest --file Lab_3.pdf
kg show lab-3-001         # подивитись фрагмент: файл, курс, сторінки, текст
```

## 3. Наповнення графа

**Витягування.** Для кожного фрагмента LLM-екстрактор (агент з доступом до файлів) отримує
інструкцію: показати фрагмент (`kg show <id>`), прочитати `ontology.yaml`, записати
`data/extracted/<id>.json` і перевірити його `kg validate <id>`. Список ще необроблених
фрагментів: `kg pending`. Формат файлу — розділ `extraction_format` в `ontology.yaml`.
Обробляйте пачками: повторний запуск пропускає вже готові фрагменти.

**Перевірка, дублікати, завантаження:**

```bash
kg validate               # схема + кожна evidence дослівно є в тексті фрагмента
kg resolve                # пропозиції злиття → data/aliases.yaml
#   відкрийте data/aliases.yaml і змініть status: pending → approved / rejected
kg load                   # у Neo4j (застосовуються лише approved-синоніми); невалідні → data/load_log.jsonl
kg stats                  # метрики витягування + здоров'я графа
kg all                    # validate → resolve → load → stats одним рядком
```

`load` ідемпотентний: повторний запуск нічого не дублює, а перевитягнутий фрагмент замінює свої
старі сліди в графі.

## 4. Перегляд графа

Neo4j Browser: http://localhost:7474 (користувач `neo4j`, пароль з `.env`). Корисні запити:

```cypher
// підграф понять навколо теми (без вузлів-фрагментів)
MATCH p=(c:Concept {name:'Динамічне планування'})-[*1..2]-(x)
WHERE NONE(n IN nodes(p) WHERE n:Chunk) RETURN p

// звідки взято зв'язок: chunk_ids і цитати
MATCH (a)-[r:DEPENDS_ON]->(b) RETURN a.name, b.name, r.chunk_ids, r.evidence LIMIT 10
```

Набір перевірок цілісності (кількість вузлів, поняття без зв'язків, сутності без джерела) —
`scripts/graph_health.cypher`, ті самі запити друкує `kg stats`.

## 5. Питання до графа через MCP

Сервер працює через stdio і лише читає базу (усі запити в READ-транзакціях; спроба запису
блокується Neo4j). Підключіть його до свого агента як локальний MCP-сервер:

- команда: `<шлях до проєкту>/.venv/Scripts/python.exe -m kg.mcp_server`
- змінна середовища: `PYTHONUTF8=1`
- робоча папка: корінь проєкту (там лежить `.env`)

Інструменти:

| Інструмент | Що робить |
| --- | --- |
| `search_concepts(query, k)` | пошук сутностей за змістом (ембединги, UA/EN) і за назвою |
| `get_neighbors(name, depth)` | сусіди сутності на 1–2 кроки з цитатами та chunk_id |
| `get_source(chunk_id)` | повний текст фрагмента: файл, сторінки, курс |

Рекомендований порядок відповіді агента: зібрати факти → розбити на твердження з `chunk_id` →
незалежний агент-перевіряльник отримує лише твердження і читає джерела (`get_source`) →
агент «адвокат диявола» шукає контраргумент → фінальна відповідь з розділами «Відповідь /
Джерела / Впевненість / Застереження / Перевірка». Якщо відповіді в графі немає — «В джерелах
цього немає».

## 6. Оцінювання

**Якість витягування.** Еталонна розмітка 20 фрагментів — `eval/gold_extraction/` (2 незалежні
анотатори-агенти + арбітр, сирі версії в `eval/panel/gold/`). Підрахунок: `kg eval-extraction` →
precision / recall / F1.

**Якість відповідей.** 50 питань — `eval/questions.yaml`. Еталони затверджує панель із 3 агентів
на різних моделях і арбітр (`eval/panel/README.md`). Порівнюються чотири конфігурації:
A — модель без джерел, B — класичний RAG по фрагментах, C — граф + перевірка,
D — той самий агентний цикл з перевіркою, але лише пошук по фрагментах (MCP-сервер `kg.mcp_chunks`).

```bash
# у .env: LLM_CLI — команда неінтерактивного CLI агента (підтримує -p і --output-format json),
#         JUDGE_MODELS — моделі суддів через кому (бажано різні), D_MCP_CONFIG — MCP-конфіг для D
PYTHONUTF8=1 .venv/Scripts/python eval/run.py panel                # рішення арбітра еталонів → questions.yaml
PYTHONUTF8=1 .venv/Scripts/python eval/run.py answer --workers 3   # можна переривати і продовжувати
PYTHONUTF8=1 .venv/Scripts/python eval/run.py judge                # 3 сліпі судді + перевірка цитат
PYTHONUTF8=1 .venv/Scripts/python eval/run.py report               # → eval/report.md (CI, kappa, C − D)
# частково: --configs A,B  --only f01,m02  --day 2026-11-29
```

Відповіді й вердикти кешуються: повторний запуск дозбирує лише те, чого немає (так економляться токени).
Сирі відповіді зберігаються в `eval/runs/<дата>/` (не в репозиторії).

## 7. Структура

```
ontology.yaml        схема графа: типи вузлів, зв'язків, правила витягування
corpus.yaml          документ → курс, зрозумілі назви файлів
src/kg/              пайплайн: ingest, readers, chunking, schema, validate, resolve,
                     load, embed, graph_read, mcp_server, quality, evaluation, pipeline (CLI)
scripts/             graph_health.cypher
eval/                questions.yaml, run.py, report.md, gold_extraction/
docs/                ARCHITECTURE.md, DEMO.md, REPORT_DRAFT.md, journal.md, огляди КТ
tests/               pytest
data/                (не комітиться) raw, converted, chunks, extracted, aliases.yaml, models
```

## 8. Типові проблеми

| Симптом | Причина / що зробити |
| --- | --- |
| `UnicodeEncodeError: 'charmap'` | не задано `PYTHONUTF8=1` |
| `ServiceUnavailable` / тести Neo4j пропущені | контейнер не запущено: `docker start veritas-neo4j` |
| DOCX без номерів сторінок | немає Word; конвертований PDF кешується в `data/converted/` |
| файл не завантажився в граф | `data/load_log.jsonl` — причина; виправте JSON і `kg validate <id>` |
| дублікати понять у графі | `kg resolve`, затвердьте пари в `data/aliases.yaml`, потім `kg load` |
| перший пошук довгий | завантажується модель ембедингів (кеш у `data/models/`) |
