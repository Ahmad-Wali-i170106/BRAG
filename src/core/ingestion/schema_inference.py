"""
Schema inference for CSV and Excel files.

Analyzes data to infer column types, nullability, and suggests primary keys.
"""

import pandas as pd
from typing import Any, Optional
from datetime import datetime
import re

from core.database.models import ColumnDefinition, TableSchema


def infer_pandas_dtype_to_postgres(pd_dtype: str, sample_values: pd.Series) -> str:
    """
    Convert pandas dtype to PostgreSQL type.
    
    Args:
        pd_dtype: Pandas dtype string
        sample_values: Sample values from the column
        
    Returns:
        PostgreSQL type string
    """
    # Handle numeric types
    if pd_dtype.startswith("int"):
        return "INTEGER"
    elif pd_dtype.startswith("float"):
        return "REAL"
    elif pd_dtype == "bool":
        return "BOOLEAN"
    
    # Handle datetime types
    elif pd_dtype.startswith("datetime"):
        return "TIMESTAMP"
    elif pd_dtype.startswith("date"):
        return "DATE"
    elif pd_dtype.startswith("time"):
        return "TIME"
    
    # Handle text types
    elif pd_dtype == "object":
        # Check if it's actually a string or mixed type
        max_length = sample_values.astype(str).str.len().max()
        if pd.isna(max_length):
            max_length = 255
        else:
            max_length = int(max_length)
        
        # Use VARCHAR with reasonable length
        if max_length <= 255:
            return f"VARCHAR({max_length})"
        elif max_length <= 65535:
            return "TEXT"
        else:
            return "TEXT"
    
    # Default to TEXT
    return "TEXT"


def detect_nullability(series: pd.Series) -> bool:
    """
    Detect if a column is nullable.
    
    Args:
        series: Pandas Series
        
    Returns:
        True if column contains nulls, False otherwise
    """
    return series.isna().any()


def suggest_primary_key(df: pd.DataFrame) -> Optional[list[str]]:
    """
    Suggest primary key columns.
    
    Looks for columns that:
    - Are unique
    - Don't contain nulls
    - Have integer or text types
    
    Args:
        df: DataFrame
        
    Returns:
        List of column names that could be primary keys, or None
    """
    candidates = []
    
    for col in df.columns:
        # Check if column is unique and not null
        if df[col].is_unique and not df[col].isna().any():
            # Prefer integer types or short text
            dtype = str(df[col].dtype)
            if dtype.startswith("int") or (dtype == "object" and df[col].astype(str).str.len().max() < 100):
                candidates.append(col)
    
    # Return first candidate, or None
    return [candidates[0]] if candidates else None


def infer_schema(
    df: pd.DataFrame,
    table_name: str,
    explicit_schema: Optional[dict[str, Any]] = None
) -> TableSchema:
    """
    Infer schema from DataFrame.
    
    Args:
        df: DataFrame to analyze
        table_name: Name for the table
        explicit_schema: Optional explicit schema override
        
    Returns:
        TableSchema object
    """
    columns = []
    
    for col_name in df.columns:
        col_series = df[col_name]
        
        # Use explicit schema if provided
        if explicit_schema and col_name in explicit_schema:
            col_def = explicit_schema[col_name]
            pg_type = col_def.get("data_type", infer_pandas_dtype_to_postgres(str(col_series.dtype), col_series))
            nullable = col_def.get("nullable", detect_nullability(col_series))
            default = col_def.get("default")
            max_length = col_def.get("max_length")
        else:
            # Infer from data
            pg_type = infer_pandas_dtype_to_postgres(str(col_series.dtype), col_series)
            nullable = detect_nullability(col_series)
            default = None
            max_length = None
            
            # Extract max_length from VARCHAR type
            if "VARCHAR" in pg_type:
                match = re.search(r"VARCHAR\((\d+)\)", pg_type)
                if match:
                    max_length = int(match.group(1))
        
        columns.append({
            "name": col_name,
            "data_type": pg_type,
            "nullable": nullable,
            "default": default,
            "max_length": max_length,
        })
    
    # Suggest primary key
    primary_key = None
    if explicit_schema and "primary_key" in explicit_schema:
        primary_key = explicit_schema["primary_key"]
    else:
        primary_key = suggest_primary_key(df)
    
    return TableSchema(
        table_name=table_name,
        columns=columns,
        primary_key=primary_key,
        indexes=None,
    )


def generate_create_table_sql(schema: TableSchema, if_not_exists: bool = True) -> str:
    """
    Generate CREATE TABLE SQL statement from schema.
    
    Args:
        schema: TableSchema object
        if_not_exists: Add IF NOT EXISTS clause
        
    Returns:
        SQL CREATE TABLE statement
    """
    parts = []
    
    # Column definitions
    for col in schema.columns:
        col_def = f'"{col["name"]}" {col["data_type"]}'
        
        if not col["nullable"]:
            col_def += " NOT NULL"
        
        if col["default"]:
            col_def += f" DEFAULT {col['default']}"
        
        parts.append(col_def)
    
    # Primary key
    if schema.primary_key:
        pk_cols = ", ".join(f'"{col}"' for col in schema.primary_key)
        parts.append(f"PRIMARY KEY ({pk_cols})")
    
    # Build SQL
    sql = f'CREATE TABLE {"IF NOT EXISTS" if if_not_exists else ""} "{schema.table_name}" (\n'
    sql += ",\n".join(f"    {part}" for part in parts)
    sql += "\n);"
    
    return sql

