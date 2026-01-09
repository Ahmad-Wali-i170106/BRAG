"""
Data ingestion module using Langchain for document loading, chunking, and vector storage.

This module provides functionality to ingest files into LanceDB using Langchain's
document loaders, text splitters, and vector store implementations.
"""

import os
import io
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    Language,
    PythonCodeTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.vectorstores import LanceDB
from langchain_community.embeddings import HuggingFaceEmbeddings
from pydantic import BaseModel, Field

from core.md_utils import docx_to_md, pdf_to_md, extract_text_from_image


class ChunkingMethod(str, Enum):
    """Enumeration of available chunking methods."""
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    MARKDOWN_HEADER = "markdown_header"
    PYTHON_CODE = "python_code"
    LANGUAGE_SPECIFIC = "language_specific"


class FileDataToAdd(BaseModel):
    """Model for file data to be added to the vector store."""
    file_id: str
    file_name: str
    content: io.BytesIO
    mime_type: str
    metadata: dict[str, Any] | None = None


class FileDataToRemove(BaseModel):
    """Model for file data to be removed from the vector store."""
    file_id: str
    file_name: str


class ChunkingConfig(BaseModel):
    """Configuration for chunking methods."""
    method: ChunkingMethod = ChunkingMethod.RECURSIVE
    chunk_size: int = Field(default=1000, ge=1, description="Size of text chunks")
    chunk_overlap: int = Field(default=200, ge=0, description="Overlap between chunks")
    
    # Recursive chunking parameters
    separators: list[str] | None = Field(
        default=None, 
        description="Custom separators for recursive chunking"
    )
    
    # Semantic chunking parameters
    embeddings: Any | None = Field(
        default=None,
        description="Embeddings model for semantic chunking"
    )
    breakpoint_threshold_type: Literal["percentile", "standard_deviation", "interquartile"] = Field(
        default="percentile",
        description="Threshold type for semantic chunking"
    )
    breakpoint_threshold_amount: float = Field(
        default=0.95,
        description="Threshold amount for semantic chunking"
    )
    
    # Markdown header chunking parameters
    headers_to_split_on: list[tuple[str, str]] | None = Field(
        default=None,
        description="Headers to split on for markdown chunking"
    )
    
    # Language-specific chunking parameters
    language: str | None = Field(
        default=None,
        description="Programming language for language-specific chunking"
    )


class TextSplitterFactory:
    """Factory for creating text splitters based on chunking method."""
    
    @staticmethod
    def create_splitter(
        config: ChunkingConfig,
        embeddings: Any | None = None
    ) -> Any:
        """
        Create a text splitter based on the chunking configuration.
        
        Args:
            config: Chunking configuration
            embeddings: Embeddings model (required for semantic chunking)
            
        Returns:
            Text splitter instance
        """
        if config.method == ChunkingMethod.RECURSIVE:
            return RecursiveCharacterTextSplitter(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                separators=config.separators,
            )
        
        elif config.method == ChunkingMethod.SEMANTIC:
            if embeddings is None:
                raise ValueError("Embeddings model is required for semantic chunking")
            return SemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type=config.breakpoint_threshold_type,
                breakpoint_threshold_amount=config.breakpoint_threshold_amount,
            )
        
        elif config.method == ChunkingMethod.MARKDOWN_HEADER:
            # headers = config.headers_to_split_on or [
            #     ("#", "Header 1"),
            #     ("##", "Header 2"),
            #     ("###", "Header 3"),
            # ]
            # markdown_splitter = MarkdownHeaderTextSplitter(
            #     headers_to_split_on=headers
            # )
            # return markdown_splitter
            # Combine with recursive splitter for fine-grained chunking
            return RecursiveCharacterTextSplitter(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
        
        elif config.method == ChunkingMethod.PYTHON_CODE:
            return PythonCodeTextSplitter(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
        
        elif config.method == ChunkingMethod.LANGUAGE_SPECIFIC:
            if config.language is None:
                raise ValueError("Language must be specified for language-specific chunking")
            try:
                lang = Language[config.language.upper()]
            except KeyError:
                raise ValueError(f"Unsupported language: {config.language}")
            
            return RecursiveCharacterTextSplitter.from_language(
                language=lang,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
        
        else:
            raise ValueError(f"Unsupported chunking method: {config.method}")


class DocumentLoaderFactory:
    """Factory for creating document loaders based on file type."""
    
    @staticmethod
    def create_loader_from_bytes(
        file_name: str,
        content: io.BytesIO | bytes,
        metadata: dict[str, Any] | None = None
    ) -> list[Document]:
        """
        Create documents from file bytes using appropriate loader.
        
        Args:
            file_name: Name of the file
            content: File content as BytesIO
            metadata: Additional metadata to add to documents
            
        Returns:
            List of Document objects
        """
        file_ext = Path(file_name).suffix.lower()
        if isinstance(content, io.BytesIO):
            content_bytes = content.getvalue()
            content.seek(0)  # Reset for potential reuse
        else:
            content_bytes = content
        base_metadata = metadata or {}
        base_metadata["source"] = file_name
        
        # Create temporary file for loaders that require file paths
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(content_bytes)
            tmp_path = tmp_file.name
        
        try:
            documents: list[Document] = []
            
            if file_ext in [".pdf"]:
                # Use PyPDFLoader
                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                documents.extend(docs)
            
            elif file_ext in [".txt", ".md"]:
                # Use TextLoader or UnstructuredMarkdownLoader
                if file_ext == ".md":
                    loader = UnstructuredMarkdownLoader(tmp_path)
                else:
                    loader = TextLoader(tmp_path, encoding="utf-8")
                docs = loader.load()
                documents.extend(docs)
            
            elif file_ext in [".doc", ".docx"]:
                # Convert to markdown first, then load
                md_content = docx_to_md(content=content_bytes)
                # Create a temporary markdown file
                with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".md") as md_file:
                    md_file.write(md_content)
                    md_path = md_file.name
                try:
                    loader = UnstructuredMarkdownLoader(md_path)
                    docs = loader.load()
                    documents.extend(docs)
                finally:
                    os.unlink(md_path)
            
            else:
                # Fallback: try to decode as text
                try:
                    text_content = content_bytes.decode("utf-8", errors="ignore")
                    documents.append(Document(
                        page_content=text_content,
                        metadata=base_metadata
                    ))
                except Exception as e:
                    raise ValueError(f"Unsupported file type: {file_ext}. Error: {e}")
            
            # Add metadata to all documents
            for doc in documents:
                doc.metadata.update(base_metadata)
            
            return documents
        
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


def get_embeddings_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu"
) -> HuggingFaceEmbeddings:
    """
    Get embeddings model for vectorization.
    
    Args:
        model_name: Name of the HuggingFace model
        device: Device to run on ("cpu" or "cuda")
        
    Returns:
        HuggingFaceEmbeddings instance
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
    )


def ingest_files(
    db_uri: str | None = None,
    table_name: str = "documents",
    files_to_add: list[FileDataToAdd] | None = None,
    files_to_remove: list[FileDataToRemove] | None = None,
    chunking_config: ChunkingConfig | None = None,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    embedding_device: str = "cpu",
) -> None:
    """
    Ingest files into LanceDB vector store using Langchain.
    
    Args:
        db_uri: URI for LanceDB connection. If None, uses LANCEDB_URI env var or "lancedb"
        table_name: Name of the table to use
        files_to_add: List of files to add to the vector store
        files_to_remove: List of files to remove from the vector store
        chunking_config: Configuration for chunking method and parameters
        embedding_model_name: Name of the embedding model to use
        embedding_device: Device to run embeddings on ("cpu" or "cuda")
    """
    files_to_add = files_to_add or []
    files_to_remove = files_to_remove or []
    chunking_config = chunking_config or ChunkingConfig()
    
    # Connect to LanceDB
    db_uri = db_uri or os.getenv("LANCEDB_URI", "lancedb")
    
    # Get embeddings model
    embeddings = get_embeddings_model(
        model_name=embedding_model_name,
        device=embedding_device
    )
    
    # Import lancedb for direct table access
    from lancedb import connect as lnconnect
    
    # Connect to LanceDB
    db = lnconnect(db_uri)
    
    # Create or get vector store
    # Check if table exists
    table_exists = table_name in db.table_names()
    
    if table_exists:
        # Table exists, connect to it
        vector_store = LanceDB(
            connection=db,
            embedding=embeddings,
            table_name=table_name,
        )
    else:
        # Table doesn't exist, create it with empty documents
        vector_store = LanceDB.from_documents(
            documents=[],
            embedding=embeddings,
            connection=db,
            table_name=table_name,
        )
    
    # Remove files first
    if files_to_remove:
        file_ids_to_remove = [f.file_id for f in files_to_remove]
        # Use the underlying table for deletion
        table = db.open_table(table_name)
        for file_id in file_ids_to_remove:
            try:
                table.delete(f"file_id = '{file_id}'")
                print(f"Removed file {file_id} from table {table_name}")
            except Exception as e:
                print(f"Error removing file {file_id}: {e}")
    
    # Add new files
    if files_to_add:
        all_documents = []
        
        for file_data in files_to_add:
            try:
                # Load documents from file content
                documents = DocumentLoaderFactory.create_loader_from_bytes(
                    file_name=file_data.file_name,
                    content=file_data.content,
                    metadata={
                        "file_id": file_data.file_id,
                        "file_name": file_data.file_name,
                        "mime_type": file_data.mime_type,
                        **(file_data.metadata or {}),
                    }
                )
                
                # Apply chunking
                text_splitter = TextSplitterFactory.create_splitter(
                    config=chunking_config,
                    embeddings=embeddings if chunking_config.method == ChunkingMethod.SEMANTIC else None
                )
                
                # Handle markdown header chunking specially
                if chunking_config.method == ChunkingMethod.MARKDOWN_HEADER:
                    headers = chunking_config.headers_to_split_on or [
                        ("#", "Header 1"),
                        ("##", "Header 2"),
                        # ("###", "Header 3"),
                    ]
                    markdown_splitter = MarkdownHeaderTextSplitter(
                        headers_to_split_on=headers
                    )
                    # First split by headers
                    chunked_docs = []
                    for doc in documents:
                        header_docs = markdown_splitter.split_text(doc.page_content)
                        for header_doc in header_docs:
                            chunked_docs.append(Document(
                                page_content=header_doc.page_content,
                                metadata={**doc.metadata, **header_doc.metadata}
                            ))
                    # Then apply recursive splitting for fine-grained chunks
                    documents = text_splitter.split_documents(chunked_docs)
                else:
                    documents = text_splitter.split_documents(documents)
                
                # Add file_id and index to each chunk
                for idx, doc in enumerate(documents):
                    doc.metadata["file_id"] = file_data.file_id
                    doc.metadata["index"] = idx
                
                all_documents.extend(documents)
                
                print(f"Processed {len(documents)} chunks from file {file_data.file_name} (id: {file_data.file_id})")
                
            except Exception as e:
                print(f"Error processing file {file_data.file_name} (id: {file_data.file_id}): {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Add all documents to vector store
        if all_documents:
            try:
                vector_store.add_documents(all_documents)
                print(f"Added {len(all_documents)} chunks to table {table_name}")
            except Exception as e:
                print(f"Error adding chunks to table: {e}")
                import traceback
                traceback.print_exc()
                raise
