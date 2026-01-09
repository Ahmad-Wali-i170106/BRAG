"""
PostgreSQL database connection and operations using asyncpg.

Provides connection pooling, async query execution, and schema introspection.
"""

import asyncpg
from typing import Any, Optional
from loguru import logger

from config.settings import settings


class PostgreSQLConnection:
    """PostgreSQL connection manager with connection pooling."""
    
    def __init__(self, dsn: Optional[str] = None):
        """
        Initialize PostgreSQL connection manager.
        
        Args:
            dsn: PostgreSQL connection string. If None, uses settings.
        """
        self.dsn = dsn or settings.postgres_dsn.replace("postgresql://", "postgresql://")
        self.pool: Optional[asyncpg.Pool] = None
    
    async def connect(self, min_size: int = 5, max_size: int = 20) -> None:
        """
        Create connection pool.
        
        Args:
            min_size: Minimum number of connections in pool
            max_size: Maximum number of connections in pool
        """
        try:
            self.pool = await asyncpg.create_pool(
                self.dsn,
                min_size=min_size,
                max_size=max_size,
                command_timeout=60,
            )
            logger.info("PostgreSQL connection pool created")
        except Exception as e:
            logger.error(f"Failed to create PostgreSQL connection pool: {e}")
            raise
    
    async def close(self) -> None:
        """Close connection pool."""
        if self.pool:
            await self.pool.close()
            logger.info("PostgreSQL connection pool closed")
    
    async def execute(self, query: str, *args: Any) -> str:
        """
        Execute a query that doesn't return rows (INSERT, UPDATE, DELETE, CREATE, etc.).
        
        Args:
            query: SQL query string
            *args: Query parameters
            
        Returns:
            Status message
        """
        if not self.pool:
            await self.connect()
        
        async with self.pool.acquire() as conn:
            result = await conn.execute(query, *args)
            return result
    
    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        """
        Execute a SELECT query and return results as list of dictionaries.
        
        Args:
            query: SQL query string
            *args: Query parameters
            
        Returns:
            List of dictionaries representing rows
        """
        if not self.pool:
            await self.connect()
        
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *args)
            # Convert Record objects to dictionaries
            return [dict(row) for row in rows]
    
    async def fetch_one(self, query: str, *args: Any) -> Optional[dict[str, Any]]:
        """
        Execute a SELECT query and return first result.
        
        Args:
            query: SQL query string
            *args: Query parameters
            
        Returns:
            Dictionary representing first row, or None if no results
        """
        if not self.pool:
            await self.connect()
        
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, *args)
            return dict(row) if row else None
    
    async def fetchval(self, query: str, *args: Any) -> Any:
        """
        Execute a query and return a single value.
        
        Args:
            query: SQL query string
            *args: Query parameters
            
        Returns:
            Single value from first row, first column
        """
        if not self.pool:
            await self.connect()
        
        async with self.pool.acquire() as conn:
            return await conn.fetchval(query, *args)
    
    async def transaction(self):
        """
        Get a transaction context manager.
        
        Usage:
            async with db.transaction() as tx:
                await tx.execute("INSERT INTO ...")
        """
        if not self.pool:
            await self.connect()
        
        return self.pool.acquire()
    
    async def list_tables(self) -> list[str]:
        """
        List all tables in the database.
        
        Returns:
            List of table names
        """
        query = """
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public' 
            AND table_type = 'BASE TABLE'
            ORDER BY table_name;
        """
        rows = await self.fetch(query)
        return [row["table_name"] for row in rows]
    
    async def describe_table(self, table_name: str) -> list[dict[str, Any]]:
        """
        Get schema information for a table.
        
        Args:
            table_name: Name of the table
            
        Returns:
            List of dictionaries with column information
        """
        query = """
            SELECT 
                column_name,
                data_type,
                character_maximum_length,
                is_nullable,
                column_default
            FROM information_schema.columns
            WHERE table_schema = 'public' 
            AND table_name = $1
            ORDER BY ordinal_position;
        """
        return await self.fetch(query, table_name)
    
    async def table_exists(self, table_name: str) -> bool:
        """
        Check if a table exists.
        
        Args:
            table_name: Name of the table
            
        Returns:
            True if table exists, False otherwise
        """
        query = """
            SELECT EXISTS (
                SELECT 1 
                FROM information_schema.tables 
                WHERE table_schema = 'public' 
                AND table_name = $1
            );
        """
        return await self.fetchval(query, table_name) or False


# Global connection instance
_db_connection: Optional[PostgreSQLConnection] = None


async def get_db() -> PostgreSQLConnection:
    """
    Get or create global database connection.
    
    Returns:
        PostgreSQLConnection instance
    """
    global _db_connection
    if _db_connection is None:
        _db_connection = PostgreSQLConnection()
        await _db_connection.connect()
    return _db_connection


async def close_db() -> None:
    """Close global database connection."""
    global _db_connection
    if _db_connection:
        await _db_connection.close()
        _db_connection = None

