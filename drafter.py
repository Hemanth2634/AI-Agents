"""
Our company is not working efficiently! we spend way too much time drafting documents and this needs to be fixed!


For the Company, You need to create an AI Agent Agentic System that can speed up drafting documents,emails,etc.
The AI Agentic System should have Human-AI collaboration meaning the Human should be able to able to provide
continous feedback and the AI Agent should be able to able to provide continous feedback and the AI Agent should 
stop when the Human is happy with the draft. The system should able to be fast and be able to save the drafts.

"""

from typing import TypedDict, Annotated, Sequence
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage # The foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage # Passes data bak to LLM after it calls a tool such as the content and the 
from langchain_core.messages import SystemMessage # Message for providing instructions to the llm
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph. message import add_messages
from langgraph.graph import StateGraph,START, END
from langgraph.prebuilt import ToolNode


load_dotenv()

document_content = ""

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage],add_messages]

@tool
def update(content:str) ->str:
    """Updates the document with the provided content."""
    global document_content
    document_content = content
    return f"Document has been updated successfully! The curent content is: \n{document_content}"

@tool
def save(filename:str) -> str:
    """Save the current document to a text file and finish the process
    
    Args:
        filename: Name for the text file.
    """
    global document_content

    if not filename.endswith('.txt'):
        filename = f"{filename}.txt"
    

    try:
        with open(filename,'w') as file:
            file.write(document_content)
        print(f"\n Document has been saved to: {filename}")
        return f"Document has been saved successfully to '{filename}'"
    except Exception as e:
        return f"Error saving document: {str(e)}"
    

tools = [update,save]

model = ChatOpenAI(model='gpt-4o').bind_tools(tools)

def our_agent(state:AgentState) -> AgentState:
    system_prompt = SystemMessage(content=f"""
    You are a Drafter, a helpful writing assistant. you are going to help the user update and modify documents.
    
    -If the user wants to update or modify content, use the 'update' tool with the complete updated content.
    -If the user wants to save and finish you need to use the 'save' tool.

    -Make sure to always show the current document state after modifications.
    The current document content is: {document_content} 
    """)

    if not  state["messages"]:
        user_input = "I'm ready to help you update a document. What would you like to create?"
        user_message = HumanMessage( content = user_input)

    else:
        user_input = input("\nWhat would you like to di with the document?")
        print(f"\n User: {user_input}")
        user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt]+ list(state["messages"]) + [user_message]

    response = model.invoke(all_messages)

    print(f"\n AI : {response.content}")

    if hasattr(response,"tool_calls") and response.tool_calls:
        print(f"USING Tools: {[tc['name']for tc in response.tool_calls]}")

    return {"messages": list(state["messages"]) + [user_message, response]}

def should_continue(state:AgentState)->AgentState:
    """Determine if we should continue or end the conversation"""
    messages = state["messages"]

    if not messages:
        return "continue"
    
    for message in reversed(messages):
        if (isinstance(message, ToolMessage) and
            "saved" in message.content.lower() and
            "document" in message.content.lower()):
            return "end"
        
    return "continue"


def print_messages(messages):
    """function I made to print the messages in a more readable format"""
    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message,ToolMessage):
            print(f"\n Tool Result: {message.content}")


graph = StateGraph(AgentState)

graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools))

graph.set_entry_point("agent")

graph.add_edge("agent","tools")

graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue" : "agent",
        "end":END,
    },
)

app = graph.compile()

def run_document_agent():
    print("\n ====DRAFTER====")
    state = {"messages":[]}

    for step in app.stream(state,stream_mode="values"):
        if "messages" in step:
            print_messages( step["messages"])
    
    print("\n ====DRAFTER FINISHED======")


if __name__ == "__main__":
    run_document_agent()
