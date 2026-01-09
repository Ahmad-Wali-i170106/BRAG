"""
Database models and schemas.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field


class TableSchema(BaseModel):
    """Schema definition for a database table."""
    
    table_name: str = Field(..., description="Name of the table")
    columns: list[dict[str, Any]] = Field(..., description="Column definitions")
    primary_key: Optional[list[str]] = Field(None, description="Primary key columns")
    indexes: Optional[list[dict[str, Any]]] = Field(None, description="Index definitions")


class ColumnDefinition(BaseModel):
    """Definition for a single column."""
    
    name: str = Field(..., description="Column name")
    data_type: str = Field(..., description="PostgreSQL data type")
    nullable: bool = Field(True, description="Whether column is nullable")
    default: Optional[str] = Field(None, description="Default value")
    max_length: Optional[int] = Field(None, description="Maximum length for text types")

