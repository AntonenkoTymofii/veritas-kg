"""Прогін оцінювання: python eval/run.py {answer|judge|report|all} [опції].

  panel   — перенести рішення арбітра панелі еталонів (eval/panel/refs/arbiter.yaml) у questions.yaml
  answer  — відповіді конфігурацій A/B/C/D на eval/questions.yaml (готові пропускаються)
  judge   — сліпа оцінка панеллю суддів (JUDGE_MODELS) + перевірка цитат
  report  — eval/report.md з таблицею метрик і прикладами помилок

Приклад: python eval/run.py answer --configs A,B --only f01,m03 --workers 2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kg import evaluation  # noqa: E402


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("step", choices=["panel", "answer", "judge", "report", "all"])
    parser.add_argument("--configs", default="A,B,C,D")
    parser.add_argument("--only", default="", help="id питань через кому")
    parser.add_argument("--day", default=None, help="папка прогону eval/runs/<day> (за замовч. сьогодні)")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    only = {x.strip() for x in args.only.split(",") if x.strip()} or None
    if args.step == "panel":
        print(evaluation.apply_reference_panel())
    if args.step in ("answer", "all"):
        evaluation.answer_all(configs, day=args.day, workers=args.workers, only=only)
    if args.step in ("judge", "all"):
        evaluation.judge_all(day=args.day, workers=args.workers)
    if args.step in ("report", "all"):
        print(evaluation.report(day=args.day))


if __name__ == "__main__":
    main()
