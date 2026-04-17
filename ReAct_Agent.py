'''

OBJECTIVES:
Learn how to create Tools in LangGraph
How to create a ReAct Graph
Work with different types of Messages such as ToolMessages
Test out robustness of our graph

Main Goal: Create a robust ReAct Agent!!!!
ReAct - Reasoning and Action

'''

from typing import TypedDict, Annotated, Sequence
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage # The foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage # Passes data bak to LLM after it calls a tool such as the content and the 
from langchain_core.messages import SystemMessage # Message for providing instructions to the llm
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph. message import add_messages
from langgraph.graph import StateGraph,START, END
from langgraph.prebuilt import ToolNode


load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage],add_messages]

@tool
def add(a:int , b:int):
    ''' this is an addition function that adds 2 numbers together '''
    return a+b

def multiply(a:int, b:int):
    ''' this is a multiplication function that multiplies 2 numbers'''
    return a*b

def substraction(a:int, b:int):
    ''' This is  a substraction function that gives you the difference between 2 numbers'''
    return a-b


tools = [add,multiply,substraction]

model = ChatOpenAI(model = "gpt-4o").bind_tools(tools)

def model_call(state:AgentState) -> AgentState:
    system_prompt = SystemMessage(content="You are my AI Assistant, please answer my query to the best of your ability")

    response = model.invoke([system_prompt], state["messages"])

    return {"messages": [response]}

def should_continue(state:AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"
    

graph = StateGraph(AgentState)
graph.add_node("model_call",model_call)


tool_node = ToolNode(tools=tools)         #important
graph.add_node("tools",tool_node)


graph.add_edge(START,"model_call")
graph.add_conditional_edges(
    "model_call",
    should_continue,
    {"end":END,
     "continue":"tools",},
)
    
graph.add_edge("tools","model_call")

app = graph.compile()

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message,tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages":[("user", "Add 40+12")]}
print_stream(app.stream(inputs,stream_node="values"))
