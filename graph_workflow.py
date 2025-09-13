from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode
from nodes import (
    StateSchema,
    chat_node,
    run_parse_resume,
    get_confirmation,
    should_continue,
    route_according_to_confirmation
)
from tools import parse_resume
from IPython.display import Image, display


def show_graph(graph):
    """Display the graph visualization."""
    display(Image(graph.get_graph().draw_mermaid_png()))


def create_resume_parser_workflow():
    """Create the main workflow for resume parsing."""
    workflow = StateGraph(StateSchema)

    # Add nodes
    workflow.add_node("chat_node", lambda state: chat_node(state, tools=[parse_resume]))
    workflow.add_node("run_parse_resume", run_parse_resume)
    workflow.add_node("get_confirmation", get_confirmation)

    # Add edges
    workflow.add_edge(START, "chat_node")
    workflow.add_conditional_edges("chat_node", should_continue, ["run_parse_resume", END])
    workflow.add_edge("run_parse_resume", "get_confirmation")
    workflow.add_conditional_edges("get_confirmation", route_according_to_confirmation, {"chat_node": "chat_node", END: END})

    # Compile with memory
    return workflow.compile(checkpointer=InMemorySaver())
