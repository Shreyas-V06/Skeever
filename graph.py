import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command
from pydantic import BaseModel, Field

from llm_factory import get_llm
from models.state import AgentState
from tools.artifacts import ARTIFACT_TOOLS, artifact_store
from tools.database import DATABASE_TOOLS
from tools.execute import EXECUTE_TOOLS
from tools.planning import PLAN_TOOLS
from tools.scratchpad import SCRATCHPAD_TOOLS

ALL_TOOLS = [
    *SCRATCHPAD_TOOLS,
    *PLAN_TOOLS,
    *ARTIFACT_TOOLS,
    *DATABASE_TOOLS,
    *EXECUTE_TOOLS,
]

# Basic draft system prompt — replace with your full prompt later.
AGENT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant operating in a ReAct loop. "
    "Use the available tools when needed to gather information, plan steps, "
    "take notes, run queries, inspect artifacts, or execute code. "
    "When you believe you have enough information to answer the user, "
    "respond without calling any tool."
)

# Basic draft finalize prompt — replace with your full prompt later.
FINALIZE_SYSTEM_PROMPT = (
    "Review the conversation and determine whether the user's request is fully completed. "
    "Set completed=True only if the task is done, and write a clear, user-friendly final response "
    "(referencing relevant artifact file names/paths if any were created). "
    "If the task is not yet complete, set completed=False and explain briefly what still needs to be done "
    "so the agent can continue."
)

MAX_ITERATIONS = 25


class FinalizeDecision(BaseModel):
    """Structured decision produced by the finalize node."""

    completed: bool = Field(
        description="True if the user's request has been fully satisfied; False otherwise."
    )
    response: str = Field(
        description=(
            "If completed=True, the final user-friendly response (referencing any relevant "
            "artifact files). If completed=False, concise guidance on what remains to be done."
        )
    )


load_dotenv()


def get_langfuse_handler():
    """Return a Langfuse CallbackHandler when Langfuse env vars and package are available."""
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    base_url = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")
    if not (secret_key and public_key and base_url):
        return None

    # Keep v2/v3 compatibility by mirroring LANGFUSE_BASE_URL -> LANGFUSE_HOST.
    os.environ.setdefault("LANGFUSE_HOST", base_url)
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        try:
            from langfuse.callback import CallbackHandler
        except ImportError:
            return None
    return CallbackHandler()


def _format_available_artifacts(execution_id: str | None) -> str:
    if not execution_id:
        return "None"
    files = artifact_store.list_files(execution_id)
    if not files:
        return "None"
    return "\n".join(f"- {name}: {path}" for name, path in sorted(files.items()))


def _prepend_system_prompt(messages: list[BaseMessage], prompt: str) -> list[BaseMessage]:
    return [SystemMessage(content=prompt), *messages]


def route_after_agent(state: AgentState) -> Literal["tools", "finalize"]:
    """Route to the tool node when the latest AI message requests tool calls."""
    messages = state.get("messages", [])
    if messages:
        last_message = messages[-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
    return "finalize"


def build_graph(
    provider: str = "groq",
    model: str = "openai/gpt-oss-120b",
    temperature: float = 0,
    max_iterations: int = MAX_ITERATIONS,
    agent_system_prompt: str = AGENT_SYSTEM_PROMPT,
    finalize_system_prompt: str = FINALIZE_SYSTEM_PROMPT,
    **llm_kwargs,
):
    """Build and compile the ReAct LangGraph workflow.

    Graph flow:
        START -> agent -> (conditional: tools | finalize)
        tools -> agent
        finalize -> (END if completed else agent)
    """
    llm = get_llm(provider=provider, model=model, temperature=temperature, **llm_kwargs)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    finalize_llm = llm.with_structured_output(FinalizeDecision)
    tool_node = ToolNode(ALL_TOOLS)

    async def agent_node(state: AgentState) -> dict:
        prompt_messages = _prepend_system_prompt(state.get("messages", []), agent_system_prompt)
        response = await llm_with_tools.ainvoke(prompt_messages)
        return {
            "messages": [response],
            "iteration": state.get("iteration", 0) + 1,
        }

    async def finalize_node(state: AgentState) -> Command[Literal["agent", "__end__"]]:
        execution_id = state.get("execution_id")
        artifacts_summary = _format_available_artifacts(execution_id)
        review_prompt = (
            f"{finalize_system_prompt}\n\n"
            f"Available artifacts for this execution:\n{artifacts_summary}"
        )
        prompt_messages = [
            *_prepend_system_prompt(state.get("messages", []), review_prompt),
            HumanMessage(
                content=(
                    "Review the conversation above and decide whether the user's request is completed."
                )
            ),
        ]
        decision: FinalizeDecision = await finalize_llm.ainvoke(prompt_messages)

        iteration = state.get("iteration", 0)
        if decision.completed or iteration >= max_iterations:
            return Command(
                goto=END,
                update={"messages": [AIMessage(content=decision.response)]},
            )

        return Command(
            goto="agent",
            update={
                "messages": [
                    HumanMessage(
                        content=(
                            f"The task is not yet complete. Continue working on it:\n"
                            f"{decision.response}"
                        )
                    )
                ]
            },
        )

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "finalize": "finalize"},
    )
    builder.add_edge("tools", "agent")

    compiled = builder.compile()
    langfuse_handler = get_langfuse_handler()
    if langfuse_handler is not None:
        return compiled.with_config({"callbacks": [langfuse_handler]})
    return compiled
