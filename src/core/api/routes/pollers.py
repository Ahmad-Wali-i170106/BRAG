"""
Google Drive poller management endpoints.
"""

import threading
import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, BackgroundTasks, status
from loguru import logger

from core.api.models.requests import PollerConfig
from core.api.models.responses import (
    PollerInfo,
    PollerStartResponse,
    PollerStatus,
)
from core.poll_gdrive import GoogleDrivePoller, drive_change_to_file_data
from core.ingestion.vector_store import ingest_files, ChunkingConfig


router = APIRouter(prefix="/api/v1/pollers", tags=["Pollers"])

# Global state for polling tasks
polling_tasks: dict[str, dict[str, Any]] = {}


async def run_poller_task(
    poller_id: str,
    config: PollerConfig,
    stop_event: threading.Event
) -> None:
    """Run Google Drive poller in background."""
    try:
        poller = GoogleDrivePoller(
            token_path=config.token_path,
            credentials_path=config.credentials_path,
        )
        
        polling_tasks[poller_id]["status"] = PollerStatus.RUNNING
        polling_tasks[poller_id]["poller"] = poller
        
        while not stop_event.is_set():
            try:
                changes = poller.poll_changes(
                    download_content=True,
                    supported_mime_types=config.supported_mime_types,
                )
                
                if changes:
                    logger.info(f"Poller {poller_id}: Found {len(changes)} changes")
                    files_to_add, files_to_remove = drive_change_to_file_data(changes)
                    
                    # Ingest files
                    ingest_files(
                        db_uri=config.db_uri,
                        table_name=config.table_name,
                        files_to_add=files_to_add,
                        files_to_remove=files_to_remove,
                        chunking_config=config.chunking_config,
                        embedding_model_name=config.embedding_model_name,
                        embedding_device=config.embedding_device,
                    )
                    
                    polling_tasks[poller_id]["files_processed"] += len(files_to_add)
                    polling_tasks[poller_id]["last_poll"] = datetime.now()
                
                # Wait for poll interval or until stopped
                if stop_event.wait(timeout=config.poll_interval):
                    break
                    
            except Exception as e:
                error_msg = str(e)
                logger.error(f"Poller {poller_id} error: {error_msg}")
                polling_tasks[poller_id]["errors"].append(error_msg)
                polling_tasks[poller_id]["status"] = PollerStatus.ERROR
                
                # Wait before retrying
                if stop_event.wait(timeout=60):
                    break
        
        polling_tasks[poller_id]["status"] = PollerStatus.STOPPED
        
    except Exception as e:
        logger.error(f"Poller {poller_id} fatal error: {e}")
        polling_tasks[poller_id]["status"] = PollerStatus.ERROR
        polling_tasks[poller_id]["errors"].append(str(e))


@router.post(
    "",
    response_model=PollerStartResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_poller(
    config: PollerConfig,
    background_tasks: BackgroundTasks,
) -> PollerStartResponse:
    """
    Start a new Google Drive poller task.
    """
    try:
        poller_id = str(uuid.uuid4())
        stop_event = threading.Event()
        
        # Initialize poller task state
        polling_tasks[poller_id] = {
            "status": PollerStatus.RUNNING,
            "config": config,
            "stop_event": stop_event,
            "poller": None,
            "last_poll": None,
            "next_poll": datetime.now(),
            "files_processed": 0,
            "errors": [],
            "created_at": datetime.now(),
        }
        
        # Start background task
        background_tasks.add_task(run_poller_task, poller_id, config, stop_event)
        
        logger.info(f"Started poller {poller_id} for folder {config.folder_path}")
        
        return PollerStartResponse(
            poller_id=poller_id,
            message="Poller started successfully",
            status=PollerStatus.RUNNING,
        )
    
    except Exception as e:
        logger.error(f"Error starting poller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start poller: {str(e)}"
        )


@router.get(
    "",
    response_model=list[PollerInfo],
)
async def list_pollers() -> list[PollerInfo]:
    """
    List all active poller tasks.
    """
    pollers = []
    for poller_id, task_data in polling_tasks.items():
        next_poll = None
        if task_data["status"] == PollerStatus.RUNNING and task_data.get("last_poll"):
            config = task_data["config"]
            next_poll = task_data["last_poll"].timestamp() + config.poll_interval
        
        pollers.append(
            PollerInfo(
                poller_id=poller_id,
                status=task_data["status"],
                folder_path=task_data["config"].folder_path,
                poll_interval=task_data["config"].poll_interval,
                last_poll=task_data.get("last_poll"),
                next_poll=datetime.fromtimestamp(next_poll) if next_poll else None,
                files_processed=task_data["files_processed"],
                errors=task_data["errors"][-10:],  # Last 10 errors
                created_at=task_data["created_at"],
            )
        )
    
    return pollers


@router.get(
    "/{poller_id}",
    response_model=PollerInfo,
)
async def get_poller(poller_id: str) -> PollerInfo:
    """
    Get information about a specific poller task.
    """
    if poller_id not in polling_tasks:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Poller {poller_id} not found"
        )
    
    task_data = polling_tasks[poller_id]
    config = task_data["config"]
    
    next_poll = None
    if task_data["status"] == PollerStatus.RUNNING and task_data.get("last_poll"):
        next_poll = datetime.fromtimestamp(
            task_data["last_poll"].timestamp() + config.poll_interval
        )
    
    return PollerInfo(
        poller_id=poller_id,
        status=task_data["status"],
        folder_path=config.folder_path,
        poll_interval=config.poll_interval,
        last_poll=task_data.get("last_poll"),
        next_poll=next_poll,
        files_processed=task_data["files_processed"],
        errors=task_data["errors"][-10:],
        created_at=task_data["created_at"],
    )


@router.delete(
    "/{poller_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def stop_poller(poller_id: str) -> None:
    """
    Stop a running poller task.
    """
    if poller_id not in polling_tasks:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Poller {poller_id} not found"
        )
    
    task_data = polling_tasks[poller_id]
    
    if task_data["status"] == PollerStatus.STOPPED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Poller {poller_id} is already stopped"
        )
    
    # Signal stop
    task_data["stop_event"].set()
    task_data["status"] = PollerStatus.STOPPED
    
    logger.info(f"Stopped poller {poller_id}")

