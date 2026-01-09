"""
LangGraph agent definition.

Defines the agent workflow for querying multiple data sources and synthesizing answers.
"""

from typing import Any
from langgraph.graph import StateGraph, END
from loguru import logger

from core.agent.nodes import (
    route_query_node,
    query_vector_node,
    query_sql_node,
    web_search_node,
    synthesize_answer_node,
)


def create_agent_graph() -> StateGraph:
    """
    Create the LangGraph agent graph.
    
    Returns:
        StateGraph instance
    """
    # Define state schema
    from typing import TypedDict
    
    class AgentState(TypedDict):
        query: str
        routing: dict[str, Any]
        vector_results: dict[str, Any]
        sql_results: dict[str, Any]
        web_results: dict[str, Any]
        answer: str
        sources: dict[str, bool]
        sql_query: str
    
    # Create graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("route", route_query_node)
    workflow.add_node("query_vector", query_vector_node)
    workflow.add_node("query_sql", query_sql_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("synthesize", synthesize_answer_node)
    
    # Define edges - sequential flow for simplicity
    # Note: This can be improved to parallel execution in future
    workflow.set_entry_point("route")
    
    # Route determines which queries to run, then we run them sequentially
    # Each query node checks routing internally and skips if not needed
    workflow.add_edge("route", "query_vector")
    workflow.add_edge("query_vector", "query_sql")
    workflow.add_edge("query_sql", "web_search")
    workflow.add_edge("web_search", "synthesize")
    workflow.add_edge("synthesize", END)
    
    # Compile graph
    app = workflow.compile()
    
    logger.info("Created LangGraph agent")
    
    return app


async def run_agent_query(query: str) -> dict[str, Any]:
    """
    Run a query through the agent.
    
    Args:
        query: Natural language query
        
    Returns:
        Dictionary with answer and sources
    """
    graph = create_agent_graph()
    
    # Initial state
    initial_state = {
        "query": query,
        "routing": {},
        "vector_results": {},
        "sql_results": {},
        "web_results": {},
        "answer": "",
        "sources": {},
        "sql_query": "",
    }
    
    # Run graph
    try:
        final_state = await graph.ainvoke(initial_state)
        return final_state
    except Exception as e:
        logger.error(f"Error running agent query: {e}")
        return {
            "query": query,
            "answer": f"Error processing query: {str(e)}",
            "sources": {},
        }

