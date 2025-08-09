from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import os

import IPython.display as Image
from langgraph.graph import StateGraph, START, END
import requests
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from IPython.display import display, Image


load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.5,
    api_key=gemini_key
)

# Define State with TypedDict, help in storing messages
class State(TypedDict):
    messages: Annotated[list, add_messages]

# creating first tool
# def search_duckduckgo(query: str):
#     """Searches DuckDuckGo using LangChain's DuckDuckGoSearchRun tool."""
#     search = DuckDuckGoSearchRun()
#     return search.invoke(query)

def wiki_search(query: str):
    """Searches Wikipedia using LangChain's WikipediaQueryRun tool."""

    api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
    wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
    return wiki_tool.invoke(query)

def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

# Binding tools to the LLM
tools = [wiki_search, add, multiply]
llm_with_tools = llm.bind_tools(tools)

def chat_with_tools(state: State):
    """Chat with tools."""
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# Build the state graph
graph_builder = StateGraph(State)

# Define the nodes
graph_builder.add_node("assistant", chat_with_tools)
graph_builder.add_node("tools", ToolNode(tools))

# Define the edges
graph_builder.add_edge(START, "assistant")
graph_builder.add_conditional_edges("assistant", tools_condition)
graph_builder.add_edge("tools", "assistant")

# Compile the graph
react_graph = graph_builder.compile()

display(Image(react_graph.get_graph().draw_mermaid_png()))

response = react_graph.invoke({"messages": [HumanMessage(content="What is the capital of France? Multiply and add 2 and 3")]})

if __name__ == "__main__":
    # print(chat_with_tools({"messages": ["Langgraph GitHub repository"]}))
    # print("Response:", response["messages"][-1].content)
    for message in response["messages"]:
        message.pretty_print()
    
