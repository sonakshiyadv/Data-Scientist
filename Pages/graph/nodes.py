from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from .state import AgentState
import json
from typing import Literal
from .tools import complete_python_task
import os
import re
import time
from dotenv import load_dotenv

load_dotenv()


tools = [complete_python_task]
tools_by_name = {t.name: t for t in tools}

with open(os.path.join(os.path.dirname(__file__), "../prompts/main_prompt.md"), "r") as file:
    prompt = file.read()

chat_template = ChatPromptTemplate.from_messages([
    ("system", prompt),
    ("placeholder", "{messages}"),
])


# Free-tier gemini-3.6-flash is 5 RPM; prefer higher-quota flash-lite models first.
GEMINI_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
]
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", GEMINI_MODELS[0])


def get_model(model_name: str):
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=0,
    )
    return chat_template | llm.bind_tools(tools)


def _quota_wait_seconds(err: Exception) -> float | None:
    text = str(err)
    if "RESOURCE_EXHAUSTED" not in text and "429" not in text:
        return None
    match = re.search(r"Please retry in ([0-9.]+)s", text)
    if match:
        return min(float(match.group(1)) + 1.0, 90.0)
    match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)s", text)
    if match:
        return min(float(match.group(1)) + 1.0, 90.0)
    return 35.0


def invoke_model(state: AgentState):
    preferred = os.environ.get("GEMINI_MODEL", GEMINI_MODEL)
    models = [preferred] + [m for m in GEMINI_MODELS if m != preferred]
    last_error = None
    for model_name in models:
        for _ in range(4):
            try:
                result = get_model(model_name).invoke(state)
                globals()["GEMINI_MODEL"] = model_name
                return result
            except Exception as err:
                last_error = err
                wait = _quota_wait_seconds(err)
                if wait is not None:
                    time.sleep(wait)
                    continue
                err_text = str(err)
                if "NOT_FOUND" in err_text or "no longer available" in err_text:
                    break
                raise
    raise last_error

def create_data_summary(state: AgentState) -> str:
    summary = ""
    variables = []
    for d in state["input_data"]:
        variables.append(d.variable_name)
        summary += f"\n\nVariable: {d.variable_name}\n"
        summary += f"Description: {d.data_description}"
    
    if "current_variables" in state:
        remaining_variables = [v for v in state["current_variables"] if v not in variables]
        for v in remaining_variables:
            summary += f"\n\nVariable: {v}"
    return summary

def route_to_tools(
    state: AgentState,
) -> Literal["tools", "__end__"]:
    """
    Use in the conditional_edge to route to the ToolNode if the last message
    has tool calls. Otherwise, route back to the agent.
    """

    if messages := state.get("messages", []):
        ai_message = messages[-1]
    else:
        raise ValueError(f"No messages found in input state to tool_edge: {state}")
    
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return "tools"
    return "__end__"

def call_model(state: AgentState):

    current_data_template  = """The following data is available:\n{data_summary}"""
    current_data_message = HumanMessage(content=current_data_template.format(data_summary=create_data_summary(state)))
    state["messages"] = [current_data_message] + state["messages"]

    llm_outputs = invoke_model(state)

    return {"messages": [llm_outputs], "intermediate_outputs": [current_data_message.content]}

def call_tools(state: AgentState):
    last_message = state["messages"][-1]
    responses = []
    if isinstance(last_message, AIMessage) and hasattr(last_message, 'tool_calls'):
        for tool_call in last_message.tool_calls:
            tool = tools_by_name[tool_call["name"]]
            try:
                responses.append(tool.invoke({**tool_call["args"], "graph_state": state}))
            except Exception as e:
                responses.append(e)

    tool_messages = []
    state_updates = {}

    for tc, response in zip(last_message.tool_calls, responses):
        if isinstance(response, Exception):
            raise response
            
        # Handle the response based on its structure
        if isinstance(response, tuple) and len(response) == 2:
            message, updates = response
        else:
            message = str(response)
            updates = {}
            
        tool_messages.append(ToolMessage(
            content=str(message),
            name=tc["name"],
            tool_call_id=tc["id"]
        ))
        state_updates.update(updates)

    if 'messages' not in state_updates:
        state_updates["messages"] = []

    state_updates["messages"] = tool_messages 
    return state_updates

