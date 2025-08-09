Source: 
https://langchain-ai.github.io/langgraph/

run
python -m venv venv
.venv/Scripts/activate
pip install -r requirements.txt

create tools
created react agent with create_react_agent (ReACT Agent) - Langgraph
used gemini llm

Created state to store the memory of the chatbot
build multiple tools
created agent

multiple agents: (To get more accurate results from the chatbot)

How Multi-agent works?
- There are different types of agents can interact with each other such as Single agent, Network agent,
Supervisor, Hierarchical agent, custom agent.

RAG & Langgraph based Chatbot
RAG - Retrieval Augmented Generation

docs -> chunks -> embeddings -> vector store -> llm
using langchain_chroma for the vector store
