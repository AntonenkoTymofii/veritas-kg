"""Тести оцінювання без виклику моделі: парсинг відповідей і метрики."""
import yaml

from kg import evaluation as ev
from kg.config import ROOT

KNOWN = {"lab-3-001", "lab-1-001", "dodatkova-informatsiia-po-pzks-2026-005"}

C_ANSWER = """Відповідь:
SDN відокремлює площину керування від площини даних [lab-3-001]. Контролером є ONOS [lab-3-001, lab-1-001].

Джерела:
- [lab-3-001] Lab_3.pdf, с. 1–3: «…»

Впевненість: 0.9

Застереження:
- немає

Перевірка: verifier — 2 supported / 0 partially / 0 unsupported; адвокат диявола — змінив відповідь: ні"""


def test_parse_confidence():
    assert ev.parse_confidence(C_ANSWER) == 0.9
    assert ev.parse_confidence("Впевненість: 0,35") == 0.35
    assert ev.parse_confidence("без оцінки") is None


def test_answer_core_hides_config_traces():
    core = ev.answer_core(C_ANSWER)
    assert core.startswith("SDN відокремлює")
    for trace in ("[", "Джерела", "Перевірка", "verifier", "Впевненість"):
        assert trace not in core


def test_claims_and_citations():
    claims = ev.claims_with_citations(C_ANSWER, KNOWN)
    assert [ids for _, ids in claims] == [["lab-3-001"], ["lab-3-001", "lab-1-001"]]
    assert claims[0][0].endswith("площини даних.") or "площини даних" in claims[0][0]
    assert ev.cited_ids("[невідомий-001] [lab-1-001]", KNOWN) == ["lab-1-001"]


def test_red_team_flag():
    assert ev.red_team_changed(C_ANSWER) is False
    assert ev.red_team_changed("адвокат диявола — змінив відповідь: так") is True
    assert ev.red_team_changed("нічого") is None


def test_parse_json_from_noisy_text():
    assert ev.parse_json('Ось: {"correct": 1, "abstained": false}') == {"correct": 1, "abstained": False}


def test_metrics_and_report():
    questions = [{"id": "f01", "type": "factual"}, {"id": "m01", "type": "multihop"},
                 {"id": "u01", "type": "unanswerable"}]
    answers = {("C", "f01"): {"text": C_ANSWER, "seconds": 80, "tokens": {"input": 10, "output": 5}},
               ("C", "m01"): {"text": "x Впевненість: 0.5", "seconds": 100, "tokens": {"input": 20, "output": 5}},
               ("C", "u01"): {"text": "В джерелах цього немає. Впевненість: 0.1", "seconds": 30,
                              "tokens": {"input": 5, "output": 1}}}
    judged = {("C", "f01"): {"judge": {"correct": 1}, "citations": {"total": 2, "supported": 2}},
              ("C", "m01"): {"judge": {"correct": 0.5}},
              ("C", "u01"): {"judge": {"correct": 1, "abstained": True, "hallucinated": False}}}
    m = ev.compute_metrics(questions, answers, judged)["C"]
    assert m["accuracy"] == 0.75 and m["hallucination"] == 0.0 and m["citations"] == 1.0
    assert (m["n_hi"], m["acc_conf_hi"]) == (1, 1.0)
    assert m["red_team"] == 0.0 and m["latency_median"] == 80
    q = {x["id"]: {**x, "question": "?", "reference": "!"} for x in questions}
    text = ev.render_report({"C": m}, ev.error_examples(list(q.values()), answers, judged), "2026-11-29", 3)
    assert "| Точність на питаннях з відповіддю (30) | 75% |" in text and "m01" in text


def test_questions_file_is_well_formed():
    path = ROOT / "eval" / "questions.yaml"
    if not path.exists():
        return
    qs = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
    assert len({q["id"] for q in qs}) == len(qs)
    counts = {t: sum(q["type"] == t for q in qs) for t in ("factual", "multihop", "unanswerable")}
    assert counts == {"factual": 15, "multihop": 15, "unanswerable": 10}
    for q in qs:
        assert q["question"].strip() and q["reference"].strip()
        if q["type"] != "unanswerable":
            assert q.get("sources"), q["id"]
