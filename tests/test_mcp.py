"""Тести MCP-сервера і запитів на читання (потрібен Neo4j з даними, інакше пропуск).

Перевіряється: відповіді містять chunk_id джерел, запис неможливий,
сервер відповідає через справжній stdio-протокол MCP.
"""
import asyncio
import json
import sys

import pytest
from neo4j import READ_ACCESS
from neo4j.exceptions import ClientError

from kg import graph_read


@pytest.fixture(scope="module")
def driver():
    try:
        from kg.db import get_driver
        drv = get_driver()
    except Exception as e:
        pytest.skip(f"Neo4j недоступний: {e}")
    if not graph_read.get_source(drv, "lab-3-001").get("text"):
        pytest.skip("у графі немає тестових даних (lab-3-001)")
    yield drv
    drv.close()


def test_search_returns_sources(driver):
    hits = graph_read.search_concepts(driver, "control plane", 3)
    # UA-поняття за EN-запитом; серед перших трьох, бо з новими курсами
    # загальні слова («Контроль») можуть мати майже такий самий бал
    assert "Площина керування" in [h["name"] for h in hits]
    assert all(h["sources"] and h["sources"][0]["chunk_id"] for h in hits)


def test_exact_name_ranks_first(driver):
    assert graph_read.search_concepts(driver, "ONOS", 3)[0]["name"] == "ONOS"


def test_neighbors_have_chunk_ids(driver):
    sub = graph_read.get_neighbors(driver, "Програмно-визначена мережа (SDN)", 2)
    assert sub["found"] and sub["relations"]
    assert all(r["chunk_ids"] for r in sub["relations"])
    assert graph_read.get_neighbors(driver, "неіснуюче поняття xyz")["found"] is False


def test_get_source(driver):
    src = graph_read.get_source(driver, "lab-3-001")
    assert src["file"] == "Lab_3.pdf" and src["page"] == 1 and "SDN" in src["text"]
    assert "error" in graph_read.get_source(driver, "nope-000")


def test_read_session_cannot_write(driver):
    with pytest.raises(ClientError):
        with driver.session(default_access_mode=READ_ACCESS) as s:
            s.execute_read(lambda tx: tx.run("CREATE (:ShouldNotExist)").consume())


def test_stdio_roundtrip(driver):
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "kg.mcp_server"],
                                       env={"PYTHONUTF8": "1"})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = {t.name for t in (await session.list_tools()).tools}
                result = await session.call_tool("get_source", {"chunk_id": "lab-3-001"})
                return tools, result

    tools, result = asyncio.run(asyncio.wait_for(run(), timeout=120))
    assert tools == {"search_concepts", "get_neighbors", "get_source"}
    payload = json.loads(result.content[0].text)
    assert payload["file"] == "Lab_3.pdf"


def test_warm_up_loads_model_once(driver):
    from kg import embed, mcp_server
    mcp_server.warm_up()
    assert embed._load.cache_info().currsize == 1          # модель уже в пам'яті
    mcp_server.warm_up()
    assert embed._load.cache_info().misses == 1            # другий прогрів не вантажить знову
