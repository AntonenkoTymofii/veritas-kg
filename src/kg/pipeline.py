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


def cmd_show(args) -> None:
    """Друкує фрагмент (метадані + текст) для екстрактора або людини."""
    for chunk in ingest_mod.iter_chunks():
        if chunk["chunk_id"] == args.chunk_id:
            print(f"chunk_id: {chunk['chunk_id']}")
            print(f"file: {chunk['file']} ({chunk['title']})")
            print(f"course: {chunk['course']}")
            print(f"pages: {chunk['page']}-{chunk['page_end']}\n")
            print(chunk["text"])
            return
    sys.exit(f"фрагмент {args.chunk_id} не знайдено")


def cmd_pending(args) -> None:
    """Список chunk_id, для яких ще немає файлу в data/extracted."""
    from kg import config
    done = {p.stem for p in config.EXTRACTED.glob("*.json")}
    for chunk in ingest_mod.iter_chunks():
        if chunk["chunk_id"] not in done and (not args.file or chunk["file"] == args.file):
            print(chunk["chunk_id"])


def cmd_validate(args) -> None:
    """Перевірка data/extracted/*.json: схема + дослівність цитат."""
    from kg.validate import validate_all
    results = validate_all(only=args.ids)
    for res in results:
        if not res.ok:
            print(f"✗ {res.path.name}")
            for err in res.errors:
                print(f"    {err}")
    bad = sum(not r.ok for r in results)
    print(f"перевірено: {len(results)}, валідних: {len(results) - bad}, з помилками: {bad}")
    if bad:
        sys.exit(1)


def cmd_load(args) -> None:
    """Завантаження в Neo4j (лише валідні файли)."""
    from kg.db import get_driver
    from kg.load import load_all
    with get_driver() as driver:
        stats = load_all(driver, only=args.ids, with_embeddings=not args.no_embed)
    print(stats)


def cmd_resolve(args) -> None:
    """Кандидати в дублікати -> data/aliases.yaml (статус pending)."""
    from kg.resolve import resolve
    entries = resolve(use_embeddings=not args.no_embed, threshold=args.threshold)
    for e in entries:
        print(f"[{e['status']}] {e['type']}: {e['canonical']}  <=  {', '.join(e['aliases'])}")
    print(f"пропозицій: {len(entries)} (див. data/aliases.yaml)")


def main(argv=None) -> None:
    """Розбір аргументів і запуск потрібного етапу."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="kg.pipeline")
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("ingest", help="data/raw -> data/chunks")
    p.add_argument("--file", help="обробити лише один файл з data/raw")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("show", help="показати фрагмент")
    p.add_argument("chunk_id")
    p.set_defaults(func=cmd_show)
    p = sub.add_parser("pending", help="фрагменти без витягування")
    p.add_argument("--file", help="лише з цього файлу data/raw")
    p.set_defaults(func=cmd_pending)
    p = sub.add_parser("validate", help="перевірити data/extracted")
    p.add_argument("ids", nargs="*", help="chunk_id (за замовчуванням — усі)")
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("load", help="завантажити в Neo4j")
    p.add_argument("ids", nargs="*", help="chunk_id (за замовчуванням — усі)")
    p.add_argument("--no-embed", action="store_true", help="не рахувати ембединги")
    p.set_defaults(func=cmd_load)
    p = sub.add_parser("resolve", help="пропозиції злиття дублікатів")
    p.add_argument("--no-embed", action="store_true", help="лише правила, без ембедингів")
    p.add_argument("--threshold", type=float, default=0.85, help="поріг косинусної близькості")
    p.set_defaults(func=cmd_resolve)
    p = sub.add_parser("all", help="усі етапи по черзі")
    p.set_defaults(func=cmd_all, file=None, ids=None, no_embed=False)
    args = parser.parse_args(argv)
    args.func(args)


def cmd_all(args) -> None:
    """Повний прогін: ingest -> load (load сам викликає validate)."""
    cmd_ingest(args)
    cmd_load(args)


if __name__ == "__main__":
    main()
