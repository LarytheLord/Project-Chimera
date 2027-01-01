"""LangGraph tool-calling workflow for Chimera Lang."""

from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

MAX_TOOL_RESULTS = 6


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    system_prompt: str


def build_agent_graph(model, tools):
    def call_model(state: AgentState):
        response = model.invoke(
            [SystemMessage(content=state["system_prompt"]), *state["messages"]]
        )
        if not getattr(response, "tool_calls", []):
            print("--- LLM chose to answer without a tool call ---")
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    def run_tools(state: AgentState):
        assistant_message = state["messages"][-1]
        for tool_call in getattr(assistant_message, "tool_calls", []):
            print(
                f"--- Calling tool: {tool_call.get('name')} | "
                f"Arguments: {tool_call.get('args', {})} ---"
            )

        result = tool_node.invoke(state)
        for message in result.get("messages", []):
            content = str(message.content)
            print(f"--- Tool result ({message.name}): {content[:500]} ---")
        return result

    def route_after_assistant(state: AgentState):
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return END

        result_count = sum(
            isinstance(message, ToolMessage) for message in state["messages"]
        )
        if result_count >= MAX_TOOL_RESULTS:
            return "tool_limit"
        return "tools"

    def stop_after_tool_limit(state: AgentState):
        recent_results = [
            f"{message.name}: {str(message.content)[:250]}"
            for message in state["messages"]
            if isinstance(message, ToolMessage)
        ][-3:]
        summary = "\n".join(recent_results) or "No tool results were returned."
        return {
            "messages": [AIMessage(
                content=(
                    "I stopped after reaching the tool-call limit without getting "
                    "a final answer. Recent tool results:\n" + summary
                )
            )]
        }

    builder = StateGraph(AgentState)
    builder.add_node("assistant", call_model)
    builder.add_node("tools", run_tools)
    builder.add_node("tool_limit", stop_after_tool_limit)
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges(
        "assistant",
        route_after_assistant,
        {"tools": "tools", "tool_limit": "tool_limit", END: END},
    )
    builder.add_edge("tools", "assistant")
    builder.add_edge("tool_limit", END)
    return builder.compile()
