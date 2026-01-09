"""
Google Drive polling module for detecting and retrieving file changes.

This module provides functionality to poll Google Drive for changes,
including new/updated files and deleted files, with the ability to
download file contents as bytes.
"""

from ast import Tuple
import os
import pickle
import io
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from googleapiclient.errors import HttpError
from requests import Request

from core.data_ingestion import FileDataToAdd, FileDataToRemove


# Scopes required for reading Drive files and changes
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']

# Default paths for token and credentials files
DEFAULT_TOKEN_PATH = 'token.pickle'
DEFAULT_CREDENTIALS_PATH = 'credentials.json'


@dataclass
class DriveChange:
    """Represents a single change detected in Google Drive."""
    file_id: str
    file_name: Optional[str] = None
    mime_type: Optional[str] = None
    is_removed: bool = False
    is_new: bool = False
    is_updated: bool = False
    version: Optional[str] = None
    content: Optional[io.BytesIO] = None
    metadata: Optional[Dict[str, Any]] = None


class GoogleDrivePoller:
    """
    A class for polling Google Drive for changes and downloading file contents.
    
    This class handles authentication, change detection, and file downloading
    from Google Drive. It maintains state to track processed files and avoid
    duplicate processing.
    """
    
    def __init__(
        self,
        token_path: str = DEFAULT_TOKEN_PATH,
        credentials_path: str = DEFAULT_CREDENTIALS_PATH,
        start_page_token: Optional[str] = None
    ):
        """
        Initialize the Google Drive poller.
        
        Args:
            token_path: Path to the saved authentication token file
            credentials_path: Path to the Google API credentials JSON file
            start_page_token: Optional starting page token for change tracking
        """
        self.token_path = token_path
        self.credentials_path = credentials_path
        self.start_page_token = start_page_token
        self.service: Optional[Any] = None
        self.credentials: Optional[Credentials] = None
        self.file_versions: Dict[str, str] = {}
    
    def authenticate(self) -> Credentials:
        """
        Authenticate with Google Drive API.
        
        Handles token loading, refresh, and initial authentication flow.
        Saves credentials for future use.
        
        Returns:
            Valid Credentials object
            
        Raises:
            FileNotFoundError: If credentials.json is not found
            RuntimeError: If authentication fails
        """
        creds = None
        
        # Try loading existing credentials
        if os.path.exists(self.token_path):
            with open(self.token_path, 'rb') as token:
                creds = pickle.load(token)
        
        # If credentials are invalid or don't exist, need to (re-)authenticate
        if not creds or not hasattr(creds, 'valid') or not creds.valid:
            if creds and hasattr(creds, 'expired') and creds.expired and \
               hasattr(creds, 'refresh_token') and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as e:
                    print(f"Credential refresh failed: {e}. Re-authenticating.")
                    creds = None  # force full login
            
            if not creds or not hasattr(creds, 'valid') or not creds.valid:
                if not os.path.exists(self.credentials_path):
                    raise FileNotFoundError(
                        f"Google API credentials.json file not found at {self.credentials_path}. "
                        f"Obtain or download it from Google Cloud console."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_path, SCOPES
                )
                creds = flow.run_local_server(port=0)
            
            # Save the credentials for future use
            with open(self.token_path, 'wb') as token:
                pickle.dump(creds, token)
        
        # Check for actual credentials object
        if not creds or not hasattr(creds, 'token'):
            raise RuntimeError(
                "Failed to obtain Google API credentials. "
                "Authentication was not successful."
            )
        
        self.credentials = creds
        return creds
    
    def get_drive_service(self) -> Any:
        """
        Get or create a Google Drive service instance.
        
        Returns:
            Google Drive API service object
        """
        if not self.credentials:
            self.authenticate()
        
        if not self.service:
            self.service = build('drive', 'v3', credentials=self.credentials)
        
        return self.service
    
    def initialize_start_page_token(self) -> str:
        """
        Initialize and retrieve the start page token for change tracking.
        
        Returns:
            The start page token string
        """
        service = self.get_drive_service()
        response = service.changes().getStartPageToken().execute()
        self.start_page_token = response.get('startPageToken')
        return self.start_page_token
    
    def download_file(
        self,
        file_id: str,
        service: Optional[Any] = None
    ) -> io.BytesIO:
        """
        Download file content from Google Drive.
        
        Args:
            file_id: The ID of the file to download
            service: Optional Drive service instance (uses self.service if not provided)
            
        Returns:
            BytesIO object containing the file content
            
        Raises:
            HttpError: If the file cannot be downloaded
        """
        if service is None:
            service = self.get_drive_service()
        
        try:
            request = service.files().get_media(fileId=file_id)
            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                status, done = downloader.next_chunk()
            fh.seek(0)
            return fh
        except HttpError as e:
            print(f"Error downloading file {file_id}: {e}")
            raise
    
    def poll_changes(
        self,
        download_content: bool = True,
        supported_mime_types: Optional[List[str]] = None
    ) -> List[DriveChange]:
        """
        Poll Google Drive for changes and return a list of DriveChange objects.
        
        This method detects:
        - New files
        - Updated files
        - Deleted files
        
        Optionally downloads file content for new/updated files.
        
        Args:
            download_content: Whether to download file content (default: True)
            supported_mime_types: List of MIME types to process. If None, processes all types.
                                 Examples: ['text/plain', 'application/pdf']
        
        Returns:
            List of DriveChange objects representing all detected changes
        """
        service = self.get_drive_service()
        changes: List[DriveChange] = []
        
        # Initialize start page token if not set
        if not self.start_page_token:
            self.initialize_start_page_token()
            print(f"Initialized startPageToken: {self.start_page_token}")
        
        page_token = self.start_page_token
        
        while page_token:
            try:
                response = service.changes().list(
                    pageToken=page_token,
                    spaces='drive',
                    fields='nextPageToken,newStartPageToken,changes('
                           'fileId,file(name, mimeType, version, md5Checksum, createdTime, modifiedTime),'
                           'removed)'
                ).execute()
            except HttpError as e:
                print(f"Error polling changes: {e}")
                break
            
            drive_changes = response.get('changes', [])
            
            for change in drive_changes:
                file_id = change.get('fileId')
                removed = change.get('removed', False)
                file_info = change.get('file')
                
                if removed:
                    # File deleted
                    change_obj = DriveChange(
                        file_id=file_id,
                        is_removed=True
                    )
                    changes.append(change_obj)
                    
                    # Clean up tracking
                    if file_id in self.file_versions:
                        del self.file_versions[file_id]
                    
                    print(f"File deleted: {file_id}")
                
                else:
                    # File added or updated
                    file_name = file_info.get('name')
                    mime_type = file_info.get('mimeType')
                    version = file_info.get('version')
                    created_time = file_info.get('createdTime')
                    modified_time = file_info.get('modifiedTime')
                    
                    # Determine if file is new or updated
                    is_new = file_id not in self.file_versions
                    is_updated = not is_new and \
                                self.file_versions.get(file_id) != version
                    
                    # Skip if version hasn't changed (no actual update)
                    if not is_new and not is_updated:
                        print(f"No change in file {file_id}, skipping.")
                        continue
                    
                    # Check if MIME type is supported
                    if supported_mime_types and mime_type not in supported_mime_types:
                        print(f"Skipping unsupported file type {mime_type} for file {file_id}")
                        continue
                    
                    print(f"Processing file {file_id} ({file_name}) of type {mime_type}")
                    
                    # Download content if requested
                    content = None
                    if download_content:
                        try:
                            content = self.download_file(file_id, service)
                        except HttpError as e:
                            print(f"Failed to download file {file_id}: {e}")
                            # Continue without content
                    
                    # Create change object
                    change_obj = DriveChange(
                        file_id=file_id,
                        file_name=file_name,
                        mime_type=mime_type,
                        is_removed=False,
                        is_new=is_new,
                        is_updated=is_updated,
                        version=version,
                        content=content,
                        metadata={
                            'createdTime': created_time,
                            'modifiedTime': modified_time,
                            'md5Checksum': file_info.get('md5Checksum')
                        }
                    )
                    changes.append(change_obj)
                    
                    # Update version tracking
                    self.file_versions[file_id] = version
            
            # Update tokens for next iteration
            page_token = response.get('nextPageToken')
            if 'newStartPageToken' in response:
                self.start_page_token = response['newStartPageToken']
        
        return changes

def drive_change_to_file_data(drive_changes: List[DriveChange]) -> Tuple[FileDataToAdd, FileDataToRemove]:
    files_to_remove: List[FileDataToRemove] = []
    files_to_add: List[FileDataToAdd] = []

    for change in drive_changes:
        if change.is_removed:
            files_to_remove.append(
                FileDataToRemove(
                    file_id=change.file_id,
                    file_name=change.file_name
                )
            )
        else:
            files_to_add.append(
                FileDataToAdd(
                    file_id=change.file_id,
                    file_name=change.file_name,
                    content=change.content,
                    mime_type=change.mime_type,
                    metadata=change.metadata
                )
            )
    return files_to_add, files_to_remove


def poll_drive_changes(
    token_path: str = DEFAULT_TOKEN_PATH,
    credentials_path: str = DEFAULT_CREDENTIALS_PATH,
    download_content: bool = True,
    supported_mime_types: Optional[List[str]] = None,
    start_page_token: Optional[str] = None
) -> List[DriveChange]:
    """
    Convenience function to poll Google Drive for changes.
    
    This is a simple wrapper around GoogleDrivePoller that handles
    the common use case of a one-time poll.
    
    Args:
        token_path: Path to the saved authentication token file
        credentials_path: Path to the Google API credentials JSON file
        download_content: Whether to download file content (default: True)
        supported_mime_types: List of MIME types to process. If None, processes all types.
        start_page_token: Optional starting page token for change tracking
    
    Returns:
        List of DriveChange objects representing all detected changes
        
    Example:
        >>> changes = poll_drive_changes(
        ...     download_content=True,
        ...     supported_mime_types=['text/plain', 'application/pdf']
        ... )
        >>> for change in changes:
        ...     if change.is_removed:
        ...         print(f"Deleted: {change.file_id}")
        ...     else:
        ...         print(f"Updated: {change.file_name}")
        ...         if change.content:
        ...             content = change.content.read()
    """
    poller = GoogleDrivePoller(
        token_path=token_path,
        credentials_path=credentials_path,
        start_page_token=start_page_token
    )
    return poller.poll_changes(
        download_content=download_content,
        supported_mime_types=supported_mime_types
    )


if __name__ == "__main__":
    import time
    import argparse
    from data_ingestion import ingest_files

    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-interval", type=int, default=30*60, help="Poll interval in seconds")
    parser.add_argument("--token-path", type=str, default=DEFAULT_TOKEN_PATH, help="Path to the saved authentication token file")
    parser.add_argument("--credentials-path", type=str, default=DEFAULT_CREDENTIALS_PATH, help="Path to the Google API credentials JSON file")
    args = parser.parse_args()

    poller = GoogleDrivePoller(
        token_path=args.token_path,
        credentials_path=args.credentials_path,
    )
    print("Polling started")
    # Poll changes in Google Drive at regular intervals
    while True:
        changes = poller.poll_changes(
            download_content=True,
            supported_mime_types=['text/plain', 'application/pdf']
        )
        
        if len(changes) > 0:
            print(f"Changes detected: {len(changes)}. Starting ingestion...")
            files_to_add, files_to_remove = drive_change_to_file_data(changes)
            ingest_files("../lancedb", "gdrive_data", files_to_add, files_to_remove)
        else:
            print("No changes detected")
        
        time.sleep(args.poll_interval) # Poll every 30 minutes

    print("Polling complete")