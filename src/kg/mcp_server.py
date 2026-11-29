"""MCP-сервер графа знань (stdio), лише на читання.

Запуск: python -m kg.mcp_server
Інструменти:
  search_concepts(query, k) — пошук понять (векторний) і сутностей за назвою;
  get_neighbors(name, depth) — підграф навколо сутності (depth ≤ 2);
  get_source(chunk_id)      — текст фрагмента з файлом і сторінкою.
Запису в базу сервер не має: усі запити йдуть у read-транзакціях (див. graph_read).
"""
from functools import lru_cache

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from kg import graph_read
from kg.db import get_driver

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)

server = MCPServer(
    name="veritas-kg",
    instructions=(
        "Граф знань навчальних матеріалів (курси ПЗКС, Системи ШІ, ПКВМ). "
        "Кожен факт має chunk_id джерела. Щоб цитувати, викликай get_source(chunk_id) "
        "і посилайся на файл і сторінку. Якщо в графі немає відповіді, так і скажи."
    ),
)


@lru_cache
def driver():
    """Одне підключення до Neo4j на весь час роботи сервера."""
    return get_driver()


@server.tool(annotations=READ_ONLY)
def search_concepts(query: str, k: int = 5) -> list[dict]:
    """Знайти поняття, теми, лабораторні або інструменти за запитом (укр. чи англ.).

    Повертає type, name, definition, score і sources (chunk_id, file, page, evidence).
    """
    return graph_read.search_concepts(driver(), query, k)


@server.tool(annotations=READ_ONLY)
def get_neighbors(name: str, depth: int = 1) -> dict:
    """Підграф навколо сутності з назвою name: вузли і зв'язки з chunk_ids та цитатами.

    depth — 1 або 2.
    """
    return graph_read.get_neighbors(driver(), name, depth)


@server.tool(annotations=READ_ONLY)
def get_source(chunk_id: str) -> dict:
    """Повний текст фрагмента-джерела: file, title, course, page, page_end, text."""
    return graph_read.get_source(driver(), chunk_id)


def main() -> None:
    """Точка входу для stdio-транспорту."""
    server.run("stdio")


if __name__ == "__main__":
    main()
