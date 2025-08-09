from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os

load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")


api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

# llm = ChatOpenAI(
#                  model="gpt-4o-mini",  # this must match the model name pulled in Ollama
#                  temperature=0,
#                  streaming=True,
#                  api_key="your_openai_api_key" 
#                 )

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.5,
    api_key=gemini_key
)

def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

tools = [wiki_tool, add]

# Tool binding
llm_with_tools = llm.bind_tools(tools)

# Tool calling
# result = llm_with_tools.invoke("add 2 and 3")
# result_content = result


# Create a React agent
react_agent = create_react_agent(llm, tools)

# Run the agent
result = react_agent.invoke({"messages": [HumanMessage(content="What is the capital of France?")]})
result_content = result["messages"][-1].content

if __name__ == "__main__":
    print("Result:", result_content)