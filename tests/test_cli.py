"""Тести командного рядка: модуль імпортується, команди без бази працюють."""
from kg import pipeline


def test_help_lists_all_commands(capsys):
    try:
        pipeline.main(["--help"])
    except SystemExit:
        pass
    out = capsys.readouterr().out
    for cmd in ["ingest", "show", "pending", "validate", "load", "resolve", "stats",
                "gold-template", "eval-extraction", "all"]:
        assert cmd in out


def test_show_unknown_chunk_exits():
    try:
        pipeline.main(["show", "no-such-chunk-000"])
    except SystemExit as e:
        assert "не знайдено" in str(e.code)
