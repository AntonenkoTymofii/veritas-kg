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
    assert m["ci"]["accuracy"][0] <= 0.75 <= m["ci"]["accuracy"][1]
    q = [{**x, "question": "?", "reference": "!"} for x in questions]
    text = ev.render_report({"C": m}, ev.error_examples(q, answers, judged), "2026-11-29", q)
    assert "| Точність на питаннях з відповіддю (2) | 75% [" in text and "m01" in text


def test_disputed_questions_are_excluded():
    questions = [{"id": "f01", "type": "factual"}, {"id": "f02", "type": "factual", "panel": "disputed"}]
    judged = {("C", "f01"): {"judge": {"correct": 1}}, ("C", "f02"): {"judge": {"correct": 0}}}
    assert ev.compute_metrics(questions, {}, judged)["C"]["accuracy"] == 1.0


def test_majority_and_kappa():
    assert ev.majority([{"correct": 1}, {"correct": 1}, {"correct": 0}])["correct"] == 1
    assert ev.majority([{"correct": 1}, {"correct": 0.5}, {"correct": 0}])["correct"] == 0.5
    assert ev.majority([{"abstained": True}, {"abstained": True}, {}])["abstained"] is True
    assert ev.fleiss_kappa([[1, 1, 1], [0, 0, 0], [0.5, 0.5, 0.5]]) == 1.0
    assert ev.fleiss_kappa([[1, 0, 0.5], [0, 1, 0.5], [0.5, 0, 1]]) < 0


def test_fleiss_kappa_textbook_value():
    # класичний приклад: 2 категорії, 3 оцінювачі, 4 об'єкти
    k = ev.fleiss_kappa([[1, 1, 1], [1, 1, 0], [0, 0, 0], [1, 0, 0]], categories=(0, 1))
    assert round(k, 3) == 0.333


def test_bootstrap_ci_is_deterministic():
    ci = ev.bootstrap_ci([1, 1, 0, 1, 0.5])
    assert ci == ev.bootstrap_ci([1, 1, 0, 1, 0.5]) and 0 <= ci[0] <= 0.7 <= ci[1] <= 1


def test_source_chunks_by_file_and_page():
    chunks = {"lab-3-002": {"file": "Lab_3.pdf", "page": 4, "page_end": 12},
              "lab-3-003": {"file": "Lab_3.pdf", "page": 11, "page_end": 17},
              "x-001": {"file": "Додаткова.docx", "page": 1, "page_end": 5}}
    assert ev.source_chunks({"sources": [{"file": "Lab_3.pdf", "page": 11}]}, chunks) == ["lab-3-002", "lab-3-003"]
    assert ev.source_chunks({"sources": [{"file": "Додаткова.pdf", "page": "2-3"}]}, chunks) == ["x-001"]
    assert ev.source_chunks({"sources": [{"chunk_id": "lab-3-002"}]}, chunks) == ["lab-3-002"]


def test_questions_file_is_well_formed():
    path = ROOT / "eval" / "questions.yaml"
    if not path.exists():
        return
    qs = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
    assert len({q["id"] for q in qs}) == len(qs)
    counts = {t: sum(q["type"] == t for q in qs) for t in ("factual", "multihop", "unanswerable")}
    assert counts["factual"] >= 15 and counts["multihop"] >= 15 and counts["unanswerable"] >= 10
    assert {q.get("panel", "accepted") for q in qs} <= {"accepted", "arbitrated", "disputed"}
    for q in qs:
        assert q["question"].strip() and q["reference"].strip()
        if q["type"] != "unanswerable":
            assert q.get("sources"), q["id"]


def test_apply_reference_panel(tmp_path):
    qpath, dpath = tmp_path / "q.yaml", tmp_path / "a.yaml"
    qpath.write_text("# шапка\n" + yaml.safe_dump({"questions": [
        {"id": "f01", "type": "factual", "question": "?", "reference": "стара", "sources": [{"chunk_id": "x-001"}]},
        {"id": "u01", "type": "unanswerable", "question": "?", "reference": "немає", "sources": []},
        {"id": "m01", "type": "multihop", "question": "?", "reference": "щось", "sources": []}]},
        allow_unicode=True), encoding="utf-8")
    dpath.write_text(yaml.safe_dump({"decisions": [
        {"id": "f01", "decision": "accepted", "agreeing": ["V1", "V2"], "answerable": True,
         "reference": "нова", "sources": [{"file": "Lab_3.pdf", "page": 4}]},
        {"id": "u01", "decision": "arbitrated", "agreeing": [], "answerable": True, "reference": "є"},
        {"id": "m01", "decision": "disputed", "answerable": False, "reference": "В джерелах цього немає"}]},
        allow_unicode=True), encoding="utf-8")
    stats = ev.apply_reference_panel(qpath, dpath)
    qs = {q["id"]: q for q in yaml.safe_load(qpath.read_text(encoding="utf-8"))["questions"]}
    assert qs["f01"]["reference"] == "нова" and qs["f01"]["reference_draft"] == "стара"
    assert {"file": "Lab_3.pdf", "page": 4} in qs["f01"]["sources"]
    assert qs["u01"]["type"] == "factual" and qs["u01"]["type_original"] == "unanswerable"
    assert qs["m01"]["panel"] == "disputed" and qs["m01"]["checked"] is False
    assert stats["type_changed"] == ["u01", "m01"] and qpath.read_text(encoding="utf-8").startswith("# шапка")


def test_significance_wording():
    assert ev.significance("C − D", {"ci": (0.0, 0.09)}).startswith("статистично незначуща")
    assert ev.significance("C − D", {"ci": (-0.03, 0.06)}).startswith("статистично незначуща")
    assert ev.significance("C − B", {"ci": (0.26, 0.53)}) == "статистично значуща перевага C"
    assert ev.significance("B − A", {"ci": (-0.4, -0.1)}) == "статистично значуща перевага A"
    assert ev.significance("C − D", None) == "—"


def test_hard_questions_are_separate():
    questions = [{"id": "f01", "type": "factual"},
                 {"id": "h01", "type": "multihop", "hard": True, "category": "chain"}]
    judged = {("C", "f01"): {"judge": {"correct": 1}}, ("C", "h01"): {"judge": {"correct": 0}},
              ("D", "f01"): {"judge": {"correct": 1}}, ("D", "h01"): {"judge": {"correct": 1}}}
    assert ev.compute_metrics(questions, {}, judged)["C"]["accuracy"] == 1.0
    hard = ev.compute_metrics(questions, {}, judged, select=ev.is_hard)["C"]
    assert hard["accuracy"] == 0.0 and hard["by_type"]["chain"] == 0.0
    assert ev.paired_difference(questions, judged, "C", "D", ev.is_hard)["diff"] == -1.0
    text = "\n".join(ev.render_hard(ev.compute_metrics(questions, {}, judged, select=ev.is_hard)))
    assert "— ланцюжки 3–4 кроки (1)" in text


def test_judged_path_uses_answer_folder(tmp_path):
    from pathlib import Path
    ans_path = tmp_path / "answers" / "B0" / "f01.json"
    assert ev.judged_path(tmp_path, ans_path) == tmp_path / "judged" / "B0" / "f01.json"
    a = {"config": "B", "id": "f01", "text": "x"}
    assert ev.answer_tag(a) == ev.answer_tag(dict(a)) != ev.answer_tag({**a, "text": "y"})
