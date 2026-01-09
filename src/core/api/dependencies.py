"""
FastAPI dependencies.
"""

from core.database.postgres import get_db, PostgreSQLConnection
from core.database.lancedb import get_lancedb, LanceDBConnection


async def get_postgres_db() -> PostgreSQLConnection:
    """Dependency for PostgreSQL connection."""
    return await get_db()


def get_lancedb_conn() -> LanceDBConnection:
    """Dependency for LanceDB connection."""
    return get_lancedb()

