"""
Query module for semantic search in LanceDB vector store with reranking and security measures.
"""

import os
import re
import html
from typing import Any, Optional, Literal
from pathlib import Path

from langchain_community.vectorstores import LanceDB
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.cross_encoders import CrossEncoder
from lancedb import connect as lnconnect
from loguru import logger

from core.ingestion.vector_store import get_embeddings_model
from config.settings import settings

# ============================================================================
# Security Constants and Whitelists
# ============================================================================

# Allowed table name pattern (alphanumeric, underscore, hyphen only)
TABLE_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,100}$")

# Allowed model name pattern (prevent path traversal)
MODEL_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9._/-]{1,200}$")

# Maximum query length
MAX_QUERY_LENGTH = 5000

# Maximum top_k value
MAX_TOP_K = 100

# Allowed device values
ALLOWED_DEVICES = {"cpu", "cuda"}

# Allowed reranker types
ALLOWED_RERANKER_TYPES = {"cross_encoder", "cohere", "none"}

ALLOWED_SEARCH_TYPES = {"similarity", "mmr", "hybrid"}


# ============================================================================
# Security Functions
# ============================================================================

def sanitize_table_name(table_name: str) -> str:
    """
    Sanitize and validate table name to prevent injection attacks.
    
    Args:
        table_name: Table name to sanitize
        
    Returns:
        Sanitized table name
        
    Raises:
        ValueError: If table name is invalid
    """
    if not table_name or not isinstance(table_name, str):
        raise ValueError("Table name must be a non-empty string")
    
    # Remove any whitespace
    table_name = table_name.strip()
    
    # Check against pattern
    if not TABLE_NAME_PATTERN.match(table_name):
        raise ValueError(
            "Table name must contain only alphanumeric characters, "
            "underscores, or hyphens (max 100 chars)"
        )
    
    # Prevent path traversal attempts
    if ".." in table_name or "/" in table_name or "\\" in table_name:
        raise ValueError("Table name contains invalid characters")
    
    return table_name


def sanitize_model_name(model_name: str) -> str:
    """
    Sanitize and validate model name to prevent path traversal.
    
    Args:
        model_name: Model name to sanitize
        
    Returns:
        Sanitized model name
        
    Raises:
        ValueError: If model name is invalid
    """
    if not model_name or not isinstance(model_name, str):
        raise ValueError("Model name must be a non-empty string")
    
    model_name = model_name.strip()
    
    # Check against pattern
    if not MODEL_NAME_PATTERN.match(model_name):
        raise ValueError("Model name contains invalid characters")
    
    # Prevent path traversal
    if ".." in model_name:
        raise ValueError("Model name contains path traversal attempt")
    
    return model_name


def sanitize_query(query: str) -> str:
    """
    Sanitize query string to prevent injection attacks.
    
    Args:
        query: Query string to sanitize
        
    Returns:
        Sanitized query string
        
    Raises:
        ValueError: If query is invalid
    """
    if not query or not isinstance(query, str):
        raise ValueError("Query must be a non-empty string")
    
    # Check length
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"Query exceeds maximum length of {MAX_QUERY_LENGTH} characters")
    
    # Remove null bytes
    query = query.replace("\x00", "")
    
    # HTML escape to prevent XSS if results are displayed
    # Note: This is a safety measure, but query text shouldn't be directly rendered
    query = html.escape(query)
    
    return query.strip()


def sanitize_metadata_filter(filter_metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
    """
    Sanitize metadata filter to prevent injection attacks.
    
    Args:
        filter_metadata: Metadata filter dictionary
        
    Returns:
        Sanitized metadata filter
        
    Raises:
        ValueError: If filter contains invalid data
    """
    if filter_metadata is None:
        return {}
    
    if not isinstance(filter_metadata, dict):
        raise ValueError("Filter metadata must be a dictionary")
    
    # Limit filter size
    if len(filter_metadata) > 20:
        raise ValueError("Filter metadata contains too many keys (max 20)")
    
    sanitized = {}
    for key, value in filter_metadata.items():
        # Validate key
        if not isinstance(key, str) or not key.replace("_", "").isalnum():
            raise ValueError(f"Invalid filter key: {key}")
        
        if len(key) > 100:
            raise ValueError(f"Filter key too long: {key}")
        
        # Validate value type
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"Filter value must be string, number, or boolean: {key}")
        
        # Sanitize string values
        if isinstance(value, str):
            if len(value) > 1000:
                raise ValueError(f"Filter value too long: {key}")
            # Remove potentially dangerous characters
            value = value.replace("\x00", "").strip()
        
        sanitized[key] = value
    
    return sanitized


def sanitize_db_uri(db_uri: Optional[str]) -> str:
    """
    Sanitize database URI to prevent path traversal.
    
    Args:
        db_uri: Database URI
        
    Returns:
        Sanitized database URI
    """
    if db_uri is None:
        return os.getenv("LANCEDB_URI", "lancedb")
    
    if not isinstance(db_uri, str):
        raise ValueError("Database URI must be a string")
    
    db_uri = db_uri.strip()
    
    # Prevent path traversal
    if ".." in db_uri:
        raise ValueError("Database URI contains path traversal attempt")
    
    # Limit length
    if len(db_uri) > 500:
        raise ValueError("Database URI too long")
    
    return db_uri


def validate_top_k(top_k: int) -> int:
    """Validate and sanitize top_k parameter."""
    if not isinstance(top_k, int):
        raise ValueError("top_k must be an integer")
    
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    
    if top_k > MAX_TOP_K:
        raise ValueError(f"top_k cannot exceed {MAX_TOP_K}")
    
    return top_k


def validate_device(device: str) -> str:
    """Validate device parameter."""
    if not isinstance(device, str):
        raise ValueError("Device must be a string")
    
    device = device.lower().strip()
    
    if device not in ALLOWED_DEVICES:
        raise ValueError(f"Device must be one of: {', '.join(ALLOWED_DEVICES)}")
    
    return device


# ============================================================================
# Reranker Functions
# ============================================================================

def get_reranker(
    reranker_type: str = "cross_encoder",
    model_name: Optional[str] = None,
    device: str = "cpu",
) -> Optional[Any]:
    """
    Get a reranker instance based on type.
    
    Args:
        reranker_type: Type of reranker ("cross_encoder", "cohere", or "none")
        model_name: Model name for cross-encoder (optional)
        device: Device to run on
        
    Returns:
        Reranker instance or None
    """
    if reranker_type == "none" or not reranker_type:
        return None
    
    if reranker_type not in ALLOWED_RERANKER_TYPES:
        raise ValueError(f"Invalid reranker type: {reranker_type}")
    
    if reranker_type == "cross_encoder":
        # Use cross-encoder for reranking
        model = model_name or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        try:
            return CrossEncoder(model_name=model, device=device)
        except Exception as e:
            # Fallback if cross-encoder not available
            return None
    
    elif reranker_type == "cohere":
        # Cohere reranker requires API key
        cohere_api_key = os.getenv("COHERE_API_KEY")
        if not cohere_api_key:
            return None
        
        try:
            from langchain_cohere import CohereRerank # type: ignore
            return CohereRerank(cohere_api_key=cohere_api_key, top_n=10)
        except ImportError:
            return None
    
    return None


def rerank_results(
    query: str,
    documents: list[dict[str, Any]],
    reranker: Any,
    top_k: int,
) -> list[dict[str, Any]]:
    """
    Rerank search results using a reranker model.
    
    Args:
        query: Search query
        documents: List of document dictionaries with 'content' key
        reranker: Reranker instance
        top_k: Number of top results to return
        
    Returns:
        Reranked list of documents
    """
    if not reranker or not documents:
        return documents[:top_k]
    
    try:
        # Extract texts for reranking
        texts = [doc["content"] for doc in documents]
        
        # Rerank using cross-encoder
        if hasattr(reranker, "predict"):
            # CrossEncoder.predict expects pairs of (query, document)
            pairs = [[query, text] for text in texts]
            scores = reranker.predict(pairs)
            
            # Combine scores with documents
            scored_docs = list(zip(documents, scores))
            
            # Sort by score (descending)
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            # Update scores and return top_k
            reranked = []
            for doc, score in scored_docs[:top_k]:
                doc["score"] = float(score)
                reranked.append(doc)
            
            return reranked
        
        # Cohere reranker
        elif hasattr(reranker, "rerank"):
            from langchain_core.documents import Document
            langchain_docs = [
                Document(page_content=doc["content"], metadata=doc.get("metadata", {}))
                for doc in documents
            ]
            reranked_docs = reranker.rerank(langchain_docs, query)
            
            # Convert back to dict format
            reranked = []
            for doc in reranked_docs[:top_k]:
                reranked.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": getattr(doc, "relevance_score", 0.0),
                })
            
            return reranked
    
    except Exception as e:
        # If reranking fails, return original results
        return documents[:top_k]
    
    return documents[:top_k]


# ===========================================================================
# Function to perform MMR Search
# ===========================================================================

def mmr_search(
    vector_store: LanceDB,
    query: str,
    k: int,
    fetch_k: int,
    lambda_mult: float = 0.5,
    filter_metadata: Optional[dict[str, Any]] = None,
) -> list[tuple[Any, float]]:
    """
    Perform Maximal Marginal Relevance search.
    
    Args:
        vector_store: LanceDB vector store instance
        query: Search query
        k: Number of results to return
        fetch_k: Number of documents to fetch before applying MMR (should be > k)
        lambda_mult: Lambda parameter (0-1), higher = more relevance, lower = more diversity
        filter_metadata: Optional metadata filters
        
    Returns:
        List of (document, score) tuples
    """
    try:
        # Validate lambda_mult
        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError("lambda_mult must be between 0.0 and 1.0")
        
        # Use Langchain's built-in MMR search
        if hasattr(vector_store, 'max_marginal_relevance_search'):
            results = vector_store.max_marginal_relevance_search(
                query=query,
                k=k,
                fetch_k=fetch_k,
                lambda_mult=lambda_mult,
            )
            # MMR doesn't return scores by default, so we'll assign 0.0
            return [(doc, 0.0) for doc in results]
        
        # If MMR not available, fall back to similarity search
        logger.warning("MMR search not available, falling back to similarity search")
        return vector_store.similarity_search_with_score(query=query, k=k)
    
    except Exception as e:
        logger.error(f"MMR search error: {e}")
        # Fallback to regular similarity search
        return vector_store.similarity_search_with_score(query=query, k=k)

# ============================================================================
# Main Query Function
# ============================================================================

def query_vector_store(
    query: str,
    table_name: str = "documents",
    top_k: int = 5,
    filter_metadata: Optional[dict[str, Any]] = None,
    embedding_model_name: str = settings.default_embedding_model,
    embedding_device: str = settings.default_embedding_device,
    db_uri: Optional[str] = None,
    reranker_type: Literal["cross_encoder", "cohere", "none"] = "cross_encoder",
    reranker_model_name: Optional[str] = None,
    use_reranker: bool = True,
    search_type: Literal["similarity", "mmr", "hybrid"] = "similarity",
    mmr_lambda: float = 0.5,
    mmr_fetch_k: int | None = None
) -> list[dict[str, Any]]:
    """
    Query the vector store for similar documents with optional reranking.
    
    This function includes comprehensive security measures to prevent:
    - SQL/NoSQL injection attacks
    - Path traversal attacks
    - Command injection
    - XSS attacks
    - Resource exhaustion
    
    Args:
        query: Search query text (will be sanitized)
        table_name: Name of the table to query (will be validated)
        top_k: Number of results to return (validated, max 100)
        filter_metadata: Optional metadata filters (will be sanitized)
        embedding_model_name: Name of the embedding model (will be validated)
        embedding_device: Device to run embeddings on ("cpu" or "cuda")
        db_uri: LanceDB URI (will be sanitized)
        reranker_type: Type of reranker to use ("cross_encoder", "cohere", or "none")
        reranker_model_name: Model name for cross-encoder reranker
        use_reranker: Whether to use reranking (default: True)
        search_type: Type of search ("similarity", "mmr", or "hybrid")
        mmr_lambda: Lambda parameter for MMR (0-1, default 0.5)
        mmr_fetch_k: Number of documents to fetch for MMR (default: top_k * 3)
        
    Returns:
        List of dictionaries with 'content', 'metadata', and 'score' keys
        
    Raises:
        ValueError: If any input validation fails
    """
    # ========================================================================
    # Security: Input Validation and Sanitization
    # ========================================================================
    
    try:
        # Sanitize all inputs
        query = sanitize_query(query)
        table_name = sanitize_table_name(table_name)
        top_k = validate_top_k(top_k)
        embedding_model_name = sanitize_model_name(embedding_model_name)
        embedding_device = validate_device(embedding_device)
        filter_metadata = sanitize_metadata_filter(filter_metadata)
        db_uri = sanitize_db_uri(db_uri)
        
        # Validate reranker type
        if reranker_type not in ALLOWED_RERANKER_TYPES:
            raise ValueError(f"Invalid reranker type: {reranker_type}")
        
        if reranker_model_name:
            reranker_model_name = sanitize_model_name(reranker_model_name)
    
    except ValueError as e:
        # Log security violation attempt
        logger.warning(f"Security validation failed: {e}")
        raise
    
    # Add validation for new parameters
    if search_type not in ALLOWED_SEARCH_TYPES:
        raise ValueError(f"Invalid search type: {search_type}")
    
    if not 0.0 <= mmr_lambda <= 1.0:
        raise ValueError("mmr_lambda must be between 0.0 and 1.0")
    
    # Set default fetch_k for MMR
    if mmr_fetch_k is None:
        mmr_fetch_k = min(top_k * 3, MAX_TOP_K)
    else:
        mmr_fetch_k = validate_top_k(mmr_fetch_k)
        if mmr_fetch_k < top_k:
            raise ValueError("mmr_fetch_k must be >= top_k")
    

    # ========================================================================
    # Database Connection (with security)
    # ========================================================================
    
    try:
        # Connect to LanceDB (path is already sanitized)
        db = lnconnect(db_uri)
        
        # Check if table exists (table name already validated)
        if table_name not in db.table_names():
            raise ValueError(f"Table {table_name} does not exist")
    
    except Exception as e:
        logger.error(f"Database connection error: {e}")
        raise ValueError(f"Failed to connect to database: {str(e)}")
    
    # ========================================================================
    # Embeddings and Vector Store
    # ========================================================================
    
    try:
        # Get embeddings model (model name already validated)
        embeddings = get_embeddings_model(
            model_name=embedding_model_name,
            device=embedding_device
        )
        
        # Connect to vector store (table name already validated)
        vector_store = LanceDB(
            connection=db,
            embedding=embeddings,
            table_name=table_name,
        )
    
    except Exception as e:
        logger.error(f"Vector store initialization error: {e}")
        raise ValueError(f"Failed to initialize vector store: {str(e)}")
    
    # ========================================================================
    # Initial Search (with expanded top_k for reranking)
    # ========================================================================
    
    # Determine initial_k based on search type and reranking
    if use_reranker:
        initial_k = top_k * 3
    elif search_type == "mmr":
        initial_k = mmr_fetch_k
    else:
        initial_k = top_k
    
    initial_k = min(initial_k, MAX_TOP_K)
    
    try:
        if search_type == "similarity":
            # Perform similarity search (query already sanitized)
            results = vector_store.similarity_search_with_score(
                query=query,
                k=initial_k,
            )
        elif search_type == "mmr":
            results = mmr_search(
                vector_store=vector_store,
                query=query,
                k=top_k,
                fetch_k=initial_k,
                lambda_mult=mmr_lambda,
                filter_metadata=filter_metadata,
            )
        elif search_type == "hybrid":
            # Use both MMR and similarity search before combining results - not much of a case to use this
            mmr_results = mmr_search(
                vector_store=vector_store,
                query=query,
                k=top_k,
                fetch_k=initial_k,
                lambda_mult=mmr_lambda,
                filter_metadata=filter_metadata,
            )
            # Also get top similarity results
            similarity_results = vector_store.similarity_search_with_score(
                query=query,
                k=top_k,
            )
            # Combine and deduplicate (prefer MMR results)
            results_dict = {}
            for doc, score in mmr_results:
                doc_id = id(doc)  # Use document ID or hash
                results_dict[doc_id] = (doc, score)
            for doc, score in similarity_results:
                doc_id = id(doc)
                if doc_id not in results_dict:
                    results_dict[doc_id] = (doc, score)
            results = list(results_dict.values())[:top_k]
    
    except Exception as e:
        # Fallback to regular similarity search
        try:
            docs = vector_store.similarity_search(
                query=query,
                k=initial_k,
            )
            results = [(doc, 0.0) for doc in docs]
        except Exception as e2:
            logger.error(f"Search error: {e2}")
            raise ValueError(f"Search failed: {str(e2)}")
    
    # ========================================================================
    # Format Initial Results
    # ========================================================================
    
    formatted_results = []
    for doc, score in results:
        # Sanitize metadata values (prevent injection in downstream processing)
        safe_metadata = {}
        for key, value in doc.metadata.items():
            if isinstance(value, str):
                # Remove null bytes and limit length
                safe_value = value.replace("\x00", "")[:1000]
                safe_metadata[key] = safe_value
            else:
                safe_metadata[key] = value
        
        formatted_results.append({
            "content": doc.page_content[:10000],  # Limit content length
            "metadata": safe_metadata,
            "score": float(score),
        })
    
    # ========================================================================
    # Apply Metadata Filters (Post-filtering with sanitized filters)
    # ========================================================================
    
    if filter_metadata:
        filtered_results = []
        for result in formatted_results:
            match = True
            for key, value in filter_metadata.items():
                # Safe comparison (values already sanitized)
                if result["metadata"].get(key) != value:
                    match = False
                    break
            if match:
                filtered_results.append(result)
        formatted_results = filtered_results
    
    # ========================================================================
    # Reranking (if enabled)
    # ========================================================================
    
    if use_reranker and reranker_type != "none":
        try:
            reranker = get_reranker(
                reranker_type=reranker_type,
                model_name=reranker_model_name,
                device=embedding_device,
            )
            
            if reranker:
                formatted_results = rerank_results(
                    query=query,
                    documents=formatted_results,
                    reranker=reranker,
                    top_k=top_k,
                )
        except Exception as e:
            logger.warning(f"Reranking failed, using original results: {e}")
            # Continue with original results if reranking fails
    
    # ========================================================================
    # Return Final Results
    # ========================================================================
    
    # Ensure we don't return more than top_k
    return formatted_results[:top_k]
