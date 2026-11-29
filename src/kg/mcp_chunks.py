"""MCP-сервер лише з фрагментами, без графа (для конфігурації D в оцінюванні).

Запуск: python -m kg.mcp_chunks
Інструменти:
  search_chunks(query, k) — векторний пошук по фрагментах (текст, файл, сторінки);
  get_source(chunk_id)    — текст фрагмента з файлом і сторінкою.
Порівняння C і D показує, скільки дає саме граф, а скільки — агентний пошук і перевірка.
"""
from functools import lru_cache

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from kg import graph_read
from kg.db import get_driver

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)

server = MCPServer(
    name="veritas-chunks",
    instructions=(
        "Фрагменти навчальних матеріалів (курси ПЗКС, Системи ШІ, ПКВМ) без графа знань. "
        "Шукай search_chunks кількома запитами, цитуй за chunk_id. Якщо відповіді немає, так і скажи."
    ),
)


@lru_cache
def driver():
    return get_driver()


@server.tool(annotations=READ_ONLY)
def search_chunks(query: str, k: int = 5) -> list[dict]:
    """Найближчі за змістом фрагменти: chunk_id, file, page, page_end, score, text."""
    return graph_read.search_chunks(driver(), query, min(int(k), 10))


@server.tool(annotations=READ_ONLY)
def get_source(chunk_id: str) -> dict:
    """Повний текст фрагмента-джерела: file, title, course, page, page_end, text."""
    return graph_read.get_source(driver(), chunk_id)


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
