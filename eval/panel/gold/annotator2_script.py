import yaml, pathlib
OUT = pathlib.Path("D:/homework/m1sem/veritas-kg/eval/panel/gold/annotator2")
OUT.mkdir(parents=True, exist_ok=True)
data = {}


def add(cid, ents, rels):
    data[cid] = (ents, rels)


def E(t, *names):
    return [(t, n) for n in names]


def related(ents, rel_map, skip=()):
    names = {n for t, n in ents}
    seen, out = set(), []
    for a, bs in rel_map.items():
        for b in bs:
            if a in names and b in names:
                k = frozenset((a, b))
                if k in seen or k in skip:
                    continue
                seen.add(k)
                out.append(("RELATED_TO", a, b))
    return out


# 1
e = E("Concept", "Автономність", "Автоматизоване прийняття рішень", "Автоматичне прийняття рішень",
      "Автоматичне машинне навчання (AutoML)", "Агент", "Адаптивність", "Аугментація даних", "Аудитоспроможність")
rm = {"Автономність": ["Автоматизоване прийняття рішень", "Автоматичне прийняття рішень", "Агент", "Адаптивність", "Аудитоспроможність"],
      "Автоматизоване прийняття рішень": ["Автоматичне прийняття рішень", "Агент"],
      "Автоматичне прийняття рішень": ["Агент"],
      "Адаптивність": ["Аудитоспроможність"]}
add("389a01ab0cc82040dfe172f94d1af720-001", e, related(e, rm))

# 2
e = E("Concept", "Кластеризація", "Ланцюжок міркувань (CoT)", "Людські цінності", "Людиноцентричний ШІ",
      "Людина в циклі", "Людина над циклом", "Людина поза циклом", "Машинне навчання", "Машинне навчання з протидією",
      "Міра F1", "Модель", "Мовна модель", "Метадані", "Надійність", "Набір даних / датасет", "Навчання без учителя",
      "Навчання з підкріпленням", "Навчання з учителем", "Напівструктуровані дані", "Наука про дані")
isa = [("IS_A", "Навчання без учителя", "Машинне навчання"), ("IS_A", "Навчання з підкріпленням", "Машинне навчання"),
       ("IS_A", "Навчання з учителем", "Машинне навчання"), ("IS_A", "Мовна модель", "Модель")]
skip = {frozenset((r[1], r[2])) for r in isa}
rm = {"Кластеризація": ["Машинне навчання", "Навчання без учителя"],
      "Ланцюжок міркувань (CoT)": ["Мовна модель"],
      "Людські цінності": ["Людиноцентричний ШІ"],
      "Людина в циклі": ["Людина над циклом", "Людина поза циклом"],
      "Людина над циклом": ["Людина поза циклом"],
      "Машинне навчання з протидією": ["Машинне навчання"],
      "Модель": ["Машинне навчання"],
      "Метадані": ["Набір даних / датасет", "Напівструктуровані дані"],
      "Набір даних / датасет": ["Машинне навчання", "Напівструктуровані дані"],
      "Навчання без учителя": ["Навчання з підкріпленням", "Навчання з учителем"],
      "Навчання з підкріпленням": ["Навчання з учителем"]}
add("389a01ab0cc82040dfe172f94d1af720-004", e, isa + related(e, rm, skip))

# dodatkova 002
P = "Планування та організація паралельних процесів"
K = "Класифікація методів і задач планування"
e = (E("Topic", "Функції розподілених ОС", P, K)
     + E("Concept", "Статично розподілена конфігурація ОС", "Планування (scheduling)", "Диспетчеризація",
         "Призначення (allocation)", "Відображення (mapping)", "Статичне планування", "Динамічне планування")
     + E("Tool", "Helios"))
r = [("INTRODUCES", P, c) for c in ["Планування (scheduling)", "Диспетчеризація", "Призначення (allocation)", "Відображення (mapping)"]]
r += [("INTRODUCES", K, c) for c in ["Статичне планування", "Динамічне планування"]]
add("dodatkova-informatsiia-po-pzks-2026-002", e, r)

# 006
e = (E("Topic", "Критерії оцінки планування", "Етапи планування")
     + E("Concept", "Діаграма Ганта", "Модифікована діаграма Ганта", "Граф системи",
         "Конвеєрний порядок проходження", "Довільний порядок проходження"))
add("dodatkova-informatsiia-po-pzks-2026-006", e, [("IS_A", "Модифікована діаграма Ганта", "Діаграма Ганта")])

# 007
e = (E("Topic", "Характеристики графа завдань")
     + E("Concept", "Динамічне планування", "Статичне планування", "Балансове планування", "Централізована диспетчеризація",
         "Децентралізована диспетчеризація", "Критичний шлях", "Ширина графа"))
add("dodatkova-informatsiia-po-pzks-2026-007", e, [("INTRODUCES", "Характеристики графа завдань", "Критичний шлях")])

# 008
e = (E("Topic", "Алгоритми призначення")
     + E("Concept", "Ранній термін виконання вершини", "Пізній термін виконання вершини", "Діаметр системи"))
add("dodatkova-informatsiia-po-pzks-2026-008", e, [])

# lab-1-001
L1 = "Лабораторна робота 1: Знайомство з Mininet"
V = "Вступ до Mininet"
C = "Виклик Mininet за допомогою CLI"
e = (E("Lab", L1) + E("Topic", V, C)
     + E("Concept", "Мережевий простір імен", "Віртуальний Ethernet-зв'язок (veth)", "Емуляція мережі",
         "Інтерфейс командного рядка (CLI)", "Контролер")
     + E("Tool", "Mininet", "Containernet", "Docker"))
r = [("USES", L1, "Mininet"), ("USES", L1, "Containernet")]
r += [("INTRODUCES", V, c) for c in ["Мережевий простір імен", "Віртуальний Ethernet-зв'язок (veth)", "Емуляція мережі"]]
r += [("USES", V, "Mininet"), ("USES", C, "Mininet"), ("INTRODUCES", C, "Інтерфейс командного рядка (CLI)")]
add("lab-1-001", e, r)

# lab-1-002
T = "Створення і імітація мережі в Mininet за допомогою графічного інтерфейсу"
e = (E("Topic", "Перевірка підключення", T) + E("Concept", "Контролер")
     + E("Tool", "Mininet", "MiniEdit", "ICMP", "ping"))
add("lab-1-002", e, [("USES", T, "MiniEdit"), ("USES", "Перевірка підключення", "ping")])

# lab-1-003
A = "Автоматичне призначення IP-адрес"
S = "Збереження і завантаження топології Mininet"
R = "Налаштування маршрутизатора r1"
e = E("Topic", A, S, R) + E("Tool", "Mininet", "MiniEdit", "zebra", "vtysh")
add("lab-1-003", e, [("USES", A, "Mininet"), ("USES", S, "MiniEdit"), ("USES", R, "zebra"), ("USES", R, "vtysh")])

# lab-1-004
NI = "Налаштування інтерфейсу маршрутизатора"
e = E("Topic", NI, "Перевірка конфігурації маршрутизатора r1") + E("Tool", "zebra", "vtysh")
add("lab-1-004", e, [("USES", NI, "zebra"), ("USES", NI, "vtysh")])

# lab-2-003
M = "Налаштування статичного MPLS з маршрутизатора r1 на маршрутизатор r2"
e = (E("Topic", M, "Відправка лейблів") + E("Concept", "Статична маршрутизація", "Мітка MPLS (label)")
     + E("Tool", "MPLS", "zebra", "vtysh", "staticd"))
add("lab-2-003", e, [("USES", M, "MPLS"), ("USES", "Відправка лейблів", "staticd"), ("USES", "Статична маршрутизація", "staticd")])

# lab1-ai
P1 = "ПР 1: Лінійна регресія"
e = E("Lab", P1) + E("Concept", "Штучний інтелект", "Машинне навчання", "Глибинне навчання", "Лінійна регресія", "Класичне програмування")
add("lab1-ai-001", e, [("PRACTICES", P1, "Лінійна регресія")])

# lab4-ai
P4 = "ПР 4: Розпізнавання жестів"
e = E("Lab", P4) + E("Concept", "Багатокласова класифікація", "Нейронна мережа") + E("Tool", "Kaggle", "LaTeX")
add("lab4-ai-001", e, [("USES", P4, "Kaggle"), ("USES", P4, "LaTeX"),
                       ("PRACTICES", P4, "Багатокласова класифікація"), ("PRACTICES", P4, "Нейронна мережа")])

# pzks-laboratorni
GT = "Загальні теоретичні відомості"
e = E("Topic", GT) + E("Concept", "Компіляція", "Паралельна комп'ютерна система (ПКС)")
add("pzks-laboratorni-001", e, [("INTRODUCES", GT, "Компіляція")])

# lektsiia-003
HPL = "HPL (High-Performance Linpack)"
TOP = "Рейтинг ТОР-500"
e = (E("Topic", TOP, "Найважливіші характеристики комп'ютерних систем", "Класифікація комп'ютерних систем")
     + E("Concept", "Rmax", "Rpeak", "Діаметр системи") + E("Tool", HPL))
add("pzks1-lektsiia-1-2-slaidy-2026-003", e, [("INTRODUCES", TOP, "Rmax"), ("INTRODUCES", TOP, "Rpeak"), ("USES", "Rmax", HPL)])

# lektsiia-004
flow = "Системи, що керуються потоком команд"
TT = "Типові топології КС"
BF = "Топологія «метелик» (Butterfly)"
FT = "Топологія «товсте дерево» (Fat tree)"
e = (E("Topic", TT)
     + E("Concept", "Системи, що керуються потоком даних (Dataflow)", flow, "ОКМД (SIMD)", "Конвеєрні системи (pipeline)",
         "СНКС (VLIW)", "МКМД (MIMD)", "Асоціативні ПКС", "Асоціативна пам'ять", BF, FT))
r = [("IS_A", c, flow) for c in ["ОКМД (SIMD)", "Конвеєрні системи (pipeline)", "СНКС (VLIW)", "МКМД (MIMD)"]]
r += [("INTRODUCES", TT, BF), ("INTRODUCES", TT, FT), ("RELATED_TO", "Асоціативні ПКС", "Асоціативна пам'ять")]
add("pzks1-lektsiia-1-2-slaidy-2026-004", e, r)

# posibnyk-002
PKS = "Паралельна комп'ютерна система (ПКС)"
KMS = "Кластерна мультикомп'ютерна система (КМС)"
RS = "Розподілена система (РС)"
DF = "Dataflow-система"
KL = "Класифікація комп'ютерних систем"
e = (E("Topic", KL)
     + E("Concept", PKS, KMS, RS, DF, "Grid-система", "Масштабованість", "Симетричність систем", "Зв'язність")
     + E("Tool", "Gigabit Ethernet", "Infiniband"))
r = [("INTRODUCES", KL, c) for c in [PKS, KMS, RS, DF]]
r += [("IS_A", PKS, RS), ("IS_A", KMS, RS), ("IS_A", "Grid-система", RS), ("IS_A", DF, PKS),
      ("USES", KMS, "Gigabit Ethernet"), ("USES", KMS, "Infiniband")]
add("pzks1-posibnyk2020-vyprav-002", e, r)

# posibnyk-012
RC = "Регулярна комунікація (Regular communication)"
GC = "Універсальна комунікація (General communication)"
OK = "Оператори комунікації"
RZ = "Регулярні зв'язки"
e = (E("Topic", "Паралельні операції", OK, RZ)
     + E("Concept", "Функція згортки (REDUCE)", RC, GC, "MOVE", "SEND", "RECEIVE") + E("Tool", "Parallaxis"))
r = [("INTRODUCES", OK, RC), ("INTRODUCES", OK, GC), ("USES", OK, "Parallaxis")]
r += [("INTRODUCES", RZ, c) for c in ["MOVE", "SEND", "RECEIVE"]]
r += [("IS_A", c, RC) for c in ["MOVE", "SEND", "RECEIVE"]]
add("pzks1-posibnyk2020-vyprav-012", e, r)

# posibnyk-019
T34 = "Автоматичне розпаралелювання програм"
T341 = "Розпаралелювання лінійних програм"
cs = ["Лінійна програма", "Інформаційний граф", "Граф паралельної форми", "Інформаційна незалежність", "Незалежність по пам'яті"]
e = E("Topic", T34, T341) + E("Concept", "Автоматичне розпаралелювання", *cs)
r = [("PART_OF", T341, T34), ("INTRODUCES", T34, "Автоматичне розпаралелювання")] + [("INTRODUCES", T341, c) for c in cs]
add("pzks1-posibnyk2020-vyprav-019", e, r)

# posibnyk-025
T344 = "Розбиття програми на асинхронні паралельні процеси"
e = (E("Topic", T344, "Розпаралелювання програм для КС, що керуються потоком даних (Dataflow)")
     + E("Concept", "Метод пірамід", "Метод гамаків", "Граф паралельної форми", "Резерв часу", "Об'єднання гілок"))
add("pzks1-posibnyk2020-vyprav-025", e,
    [("INTRODUCES", T344, c) for c in ["Метод пірамід", "Метод гамаків", "Резерв часу", "Об'єднання гілок"]])

for cid, (ents, rels) in data.items():
    names = {n for t, n in ents}
    assert len(names) == len(ents), cid
    for t, a, b in rels:
        assert a in names and b in names, (cid, a, b)
    doc = {"chunk_id": cid, "annotator": "annotator2",
           "entities": [{"type": t, "name": n} for t, n in ents],
           "relations": [{"type": t, "from": a, "to": b} for t, a, b in rels]}
    (OUT / f"{cid}.yaml").write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")

ids = sorted(p.stem for p in pathlib.Path("D:/homework/m1sem/veritas-kg/eval/gold_extraction").glob("*.yaml"))
for cid in ids:
    d = yaml.safe_load((OUT / f"{cid}.yaml").read_text(encoding="utf-8"))
    print(cid, len(d["entities"]), len(d["relations"]))
