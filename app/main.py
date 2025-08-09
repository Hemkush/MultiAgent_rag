from typing import List, Dict
from langgraph.graph import StateGraph, START, END
from langchain_ollama.llms import OllamaLLM
from langchain_ollama import ChatOllama

# Define State
class State(Dict):
    messages: List[Dict[str, str]]

# Step:2 Initialize STateGraph
graph_builder = StateGraph(State)

# Step:3 Define LLM
llm = ChatOllama(
                 model="mistral",  # this must match the model name pulled in Ollama
                 temperature=0.5,
                 streaming=True  
                )

# Step:4 Define chatbot function
def chatbot(state: State):
    response = llm.invoke(state["messages"])
    state["messages"].append({"role": "assistant", "content": response.content})
    return {"messages": state["messages"]}

# Step:5 Define the graph
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# Step:6 Compile the graph
graph = graph_builder.compile()

# Stream updates
def stream_graph_updates(user_input: str):
    state = {"messages": [{"role": "user", "content": user_input}]}
    for event in graph.stream(state):
        for value in event.values():
            print("Assistant:", value["messages"][-1]["content"])

# Run the chatbot with user input
if __name__ == "__main__":
    while True:
        try:
            user_input = input("User: ")
            if user_input.lower() in ["exit", "quit", "q"]:
                print("Exiting the chatbot.")
                break
            stream_graph_updates(user_input)
        except Exception as e:
            print("An error occurred:", e)
            break