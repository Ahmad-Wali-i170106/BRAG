"""
MCP tool for writing files to local filesystem.

Provides safe file writing with path validation.
"""

import os
from pathlib import Path
from typing import Any
from loguru import logger

# Allowed base directory for file writes (prevent directory traversal)
ALLOWED_BASE_DIR = Path.cwd() / "output"


async def write_file_tool(
    file_path: str,
    content: str,
    create_dirs: bool = True,
) -> dict[str, Any]:
    """
    Write text content to a file.
    
    Args:
        file_path: Relative path to the file (within allowed directory)
        content: Text content to write
        create_dirs: Whether to create parent directories if they don't exist
        
    Returns:
        Dictionary with result status
    """
    try:
        # Normalize path
        file_path = file_path.lstrip("/")
        
        # Resolve full path
        full_path = (ALLOWED_BASE_DIR / file_path).resolve()
        
        # Validate path is within allowed directory (prevent directory traversal)
        try:
            full_path.relative_to(ALLOWED_BASE_DIR.resolve())
        except ValueError:
            return {
                "error": "Path outside allowed directory",
                "file_path": file_path,
            }
        
        # Create parent directories if needed
        if create_dirs:
            full_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write file
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        
        logger.info(f"Wrote file: {full_path}")
        
        return {
            "success": True,
            "file_path": str(full_path),
            "size": len(content),
        }
    except Exception as e:
        logger.error(f"Error writing file: {e}")
        return {
            "error": str(e),
            "file_path": file_path,
        }


# Tool definitions for MCP
FILE_WRITE_TOOLS = [
    {
        "name": "write_file",
        "description": "Write text content to a file in the output directory",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path to the file (within output directory)",
                },
                "content": {
                    "type": "string",
                    "description": "Text content to write",
                },
                "create_dirs": {
                    "type": "boolean",
                    "description": "Create parent directories if they don't exist (default: true)",
                    "default": True,
                },
            },
            "required": ["file_path", "content"],
        },
    },
]

