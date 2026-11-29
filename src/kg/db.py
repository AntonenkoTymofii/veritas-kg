"""Підключення до Neo4j за параметрами з .env."""
import os

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase

from kg import config


def get_driver() -> Driver:
    """Драйвер Neo4j (URI, користувач і пароль беруться з .env)."""
    load_dotenv(config.ROOT / ".env")
    driver = GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]),
        notifications_min_severity="OFF",   # без попереджень про ще не створені властивості
    )
    driver.verify_connectivity()
    return driver
