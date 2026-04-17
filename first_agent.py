from typing import TypedDict, List
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv #used to store secret stuff

load_dotenv()

class AgentState(TypedDict):
    messages : List[HumanMessage]

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",
    api_version="v1",
    google_api_key="AIzaSyBjgVXh9ldkahurbkTO-JdsQJZkF5dY7ws"
)

def process(state: AgentState) -> AgentState:
    response = llm.invoke(state["messages"])
    print(f"\n AI : {response.content}")
    return state


graph = StateGraph(AgentState)
graph.add_node("process",process)
graph.add_edge(START,"process")
graph.add_edge("process",END)
agent= graph.compile()

user_input = input("Enter :")

while user_input != "exist":
    agent.invoke({"messages":[HumanMessage(content=user_input)]})
    user_input = input("Enter :")
