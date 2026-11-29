"""Командний рядок пайплайна: python -m kg.pipeline <етап> [параметри]."""
import argparse
import sys

from kg import ingest as ingest_mod


def cmd_ingest(args) -> None:
    """Фрагментація документів з data/raw."""
    stats = ingest_mod.ingest(only=args.file)
    for name, n in stats.items():
        print(f"{n:4d}  {name}")
    print(f"разом фрагментів: {sum(stats.values())}")


def main(argv=None) -> None:
    """Розбір аргументів і запуск потрібного етапу."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="kg.pipeline")
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("ingest", help="data/raw -> data/chunks")
    p.add_argument("--file", help="обробити лише один файл з data/raw")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("all", help="усі етапи по черзі")
    p.set_defaults(func=cmd_all, file=None)
    args = parser.parse_args(argv)
    args.func(args)


def cmd_all(args) -> None:
    """Повний прогін (етапи додаються по мірі реалізації)."""
    cmd_ingest(args)


if __name__ == "__main__":
    main()
