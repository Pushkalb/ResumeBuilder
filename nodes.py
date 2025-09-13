from typing import TypedDict, Annotated
from langgraph.graph import END
from langgraph.types import Command, interrupt
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from models import AllExperiences
from tools import parse_resume
from llm_setup import create_chat_llm


class StateSchema(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    resume: str
    experiences: AllExperiences
    confirmation: str


def run_parse_resume(state: StateSchema) -> StateSchema:
    """Node to run the resume parsing tool."""
    print("STATE: ", state["messages"][-1])
    message = state["messages"][-1].tool_calls[0]['args']['h_input']
    print("MESSAGE: ", message)
    resume = state["messages"][-1].tool_calls[0]['args']['resume']
    print("Resume is taken care of")

    output, ai_message = parse_resume.invoke({"resume": resume, "h_input": message})
    print("Resume Parsed: ", output)

    return {"experiences": output, "messages": [ai_message]}


def get_confirmation(state: StateSchema) -> StateSchema:
    """Node to get user confirmation on parsed experiences."""
    experiences = state["experiences"]
    feedback = interrupt("Please provide confirmation if this looks good")

    print("Control AFTER INTERRUPT")
    human_message = HumanMessage(content=f"Here's my feedback: " + feedback)

    if "yes" in feedback.lower():
        ai_message = AIMessage(content="Please let me know what how I can help you next.")
        confirmation = "Confirmed"
        return {"confirmation": confirmation, "messages": [human_message, ai_message]}
    else:
        confirmation = ""
        return {"confirmation": confirmation, "messages": [human_message]}


def chat_node(state: StateSchema, tools=None) -> StateSchema:
    """Main chat node that handles user interactions."""
    print("Entering Chat Node now.")
    human_message = state["messages"][-1]
    resume_text = state["resume"]
    confirmation = state["confirmation"]

    chat_llm = create_chat_llm(tools=tools)
    ai_message = chat_llm.invoke({"input": human_message, "resume": resume_text, "confirmation": confirmation})

    print("RETURNING AI MESSAGE:  ", ai_message)
    return {"messages": [ai_message]}


def should_continue(state: StateSchema):
    """Conditional function to determine next step."""
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "run_parse_resume"
    return END


def route_according_to_confirmation(state: StateSchema) -> str:
    """Route based on user confirmation."""
    confirmation = state["confirmation"]
    if confirmation == "Confirmed":
        return END
    else:
        return "chat_node"
