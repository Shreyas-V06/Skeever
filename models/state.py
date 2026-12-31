from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared LangGraph state for a single agentic conversation execution."""

    messages: Annotated[list, add_messages]
    execution_id: str
    iteration: int
