"""
Agent node implementations for LangGraph.

Defines the logic for each node in the agent graph.
"""

from typing import Any
from loguru import logger

from core.agent.tools import get_agent_tools
from core.query.nlp_to_sql import convert_nl_to_sql, get_schema_info
from core.database.postgres import get_db
from typing import Any


async def route_query_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Route query to determine which data sources are needed.
    
    Analyzes the query to determine if it needs:
    - Vector store (semantic/document search)
    - SQL database (structured data)
    - Web search (external information)
    
    Args:
        state: Agent state dictionary
        
    Returns:
        Updated state with routing decisions
    """
    query = state.get("query", "")
    query_lower = query.lower()
    
    # Simple heuristics for routing
    # In production, use an LLM to analyze the query
    needs_vector = any(keyword in query_lower for keyword in [
        "document", "text", "content", "similar", "semantic", "find information about",
    ])
    
    needs_sql = any(keyword in query_lower for keyword in [
        "table", "database", "count", "sum", "average", "max", "min", "how many",
        "list all", "show", "select", "query data",
    ])
    
    needs_web = any(keyword in query_lower for keyword in [
        "current", "latest", "recent", "news", "today", "now", "web", "internet",
    ])
    
    state["routing"] = {
        "needs_vector": needs_vector,
        "needs_sql": needs_sql,
        "needs_web": needs_web,
    }
    
    logger.info(f"Routed query: vector={needs_vector}, sql={needs_sql}, web={needs_web}")
    
    return state


async def query_vector_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Query vector store node.
    
    Args:
        state: Agent state dictionary
        
    Returns:
        Updated state with vector store results
    """
    if not state.get("routing", {}).get("needs_vector", False):
        state["vector_results"] = []
        return state
    
    try:
        from core.agent.tools import lancedb_query
        
        query = state.get("query", "")
        result = await lancedb_query.invoke({
            "query": query,
            "table_name": "documents",
            "top_k": 5,
        })
        
        state["vector_results"] = result
        logger.info(f"Vector query returned {len(result.get('results', []))} results")
    except Exception as e:
        logger.error(f"Error querying vector store: {e}")
        state["vector_results"] = {"error": str(e)}
    
    return state


async def query_sql_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Query SQL database node.
    
    Args:
        state: Agent state dictionary
        
    Returns:
        Updated state with SQL results
    """
    if not state.get("routing", {}).get("needs_sql", False):
        state["sql_results"] = []
        return state
    
    try:
        db = await get_db()
        
        # Get schema info
        schema_info = await get_schema_info(db)
        
        # Convert NL to SQL
        query = state.get("query", "")
        sql_query = await convert_nl_to_sql(query, schema_info)
        
        # Execute query
        from core.query.sql import execute_sql_query
        results = await execute_sql_query(sql_query, db)
        
        state["sql_results"] = results
        state["sql_query"] = sql_query
        logger.info(f"SQL query returned {results.get('row_count', 0)} rows")
    except Exception as e:
        logger.error(f"Error querying SQL database: {e}")
        state["sql_results"] = {"error": str(e)}
    
    return state


async def web_search_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Web search node.
    
    Args:
        state: Agent state dictionary
        
    Returns:
        Updated state with web search results
    """
    if not state.get("routing", {}).get("needs_web", False):
        state["web_results"] = []
        return state
    
    try:
        from core.agent.tools import web_search
        
        query = state.get("query", "")
        result = await web_search.invoke({
            "query": query,
            "max_results": 5,
        })
        
        state["web_results"] = result
        logger.info(f"Web search returned {len(result.get('results', []))} results")
    except Exception as e:
        logger.error(f"Error performing web search: {e}")
        state["web_results"] = {"error": str(e)}
    
    return state


async def synthesize_answer_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Synthesize final answer from all retrieved information.
    
    Args:
        state: Agent state dictionary
        
    Returns:
        Updated state with final answer
    """
    from langchain_openai import ChatOpenAI
    from langchain_anthropic import ChatAnthropic
    from langchain_core.prompts import ChatPromptTemplate
    from config.settings import settings
    
    # Get LLM
    if settings.openai_api_key:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=settings.openai_api_key)
    elif settings.anthropic_api_key:
        llm = ChatAnthropic(model="claude-3-5-sonnet-20241022", temperature=0, api_key=settings.anthropic_api_key)
    else:
        state["answer"] = "Error: No LLM API key configured"
        return state
    
    # Collect all retrieved information
    vector_results = state.get("vector_results", {})
    sql_results = state.get("sql_results", {})
    web_results = state.get("web_results", {})
    
    # Build context
    context_parts = []
    
    if vector_results and not vector_results.get("error"):
        context_parts.append("Vector Store Results:")
        for result in vector_results.get("results", [])[:3]:
            context_parts.append(f"- {result.get('content', '')[:200]}...")
    
    if sql_results and not sql_results.get("error"):
        context_parts.append("\nSQL Database Results:")
        context_parts.append(f"Query: {state.get('sql_query', '')}")
        for row in sql_results.get("results", [])[:5]:
            context_parts.append(f"- {row}")
    
    if web_results and not web_results.get("error"):
        context_parts.append("\nWeb Search Results:")
        for result in web_results.get("results", [])[:3]:
            context_parts.append(f"- {result.get('title', '')}: {result.get('snippet', '')[:200]}...")
    
    context = "\n".join(context_parts) if context_parts else "No relevant information found."
    
    # Create prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on retrieved information.

Use the following information to answer the user's question. If the information doesn't contain the answer, say so clearly.

Be concise and accurate. Cite sources when possible."""),
        ("user", """Question: {query}

Retrieved Information:
{context}

Provide a comprehensive answer based on the retrieved information:"""),
    ])
    
    # Generate answer
    try:
        chain = prompt | llm
        answer = await chain.ainvoke({
            "query": state.get("query", ""),
            "context": context,
        })
        
        state["answer"] = answer.content if hasattr(answer, "content") else str(answer)
        state["sources"] = {
            "vector": bool(vector_results and not vector_results.get("error")),
            "sql": bool(sql_results and not sql_results.get("error")),
            "web": bool(web_results and not web_results.get("error")),
        }
    except Exception as e:
        logger.error(f"Error synthesizing answer: {e}")
        state["answer"] = f"Error generating answer: {str(e)}"
    
    return state

