"""
LanceDB connection and operations wrapper.
"""

import os
from typing import Optional
from lancedb import connect as lnconnect
from loguru import logger

from config.settings import settings


class LanceDBConnection:
    """LanceDB connection manager."""
    
    def __init__(self, db_uri: Optional[str] = None):
        """
        Initialize LanceDB connection.
        
        Args:
            db_uri: LanceDB URI. If None, uses settings.
        """
        self.db_uri = db_uri or settings.lancedb_uri
        self.db = None
    
    def connect(self):
        """Connect to LanceDB."""
        try:
            self.db = lnconnect(self.db_uri)
            logger.info(f"Connected to LanceDB at {self.db_uri}")
            return self.db
        except Exception as e:
            logger.error(f"Failed to connect to LanceDB: {e}")
            raise
    
    def get_connection(self):
        """Get or create connection."""
        if self.db is None:
            self.connect()
        return self.db
    
    def list_tables(self) -> list[str]:
        """List all tables in the database."""
        if self.db is None:
            self.connect()
        return self.db.table_names()
    
    def table_exists(self, table_name: str) -> bool:
        """Check if a table exists."""
        if self.db is None:
            self.connect()
        return table_name in self.db.table_names()


# Global connection instance
_lancedb_connection: Optional[LanceDBConnection] = None


def get_lancedb(db_uri: Optional[str] = None) -> LanceDBConnection:
    """
    Get or create global LanceDB connection.
    
    Args:
        db_uri: Optional LanceDB URI
        
    Returns:
        LanceDBConnection instance
    """
    global _lancedb_connection
    if _lancedb_connection is None:
        _lancedb_connection = LanceDBConnection(db_uri)
        _lancedb_connection.connect()
    return _lancedb_connection

