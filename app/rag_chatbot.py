from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from typing_extensions import TypedDict, List
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")

vector_store = Chroma(persist_directory="./chroma_db", embedding_function=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.5,
    api_key=gemini_key
)

CUSTOM_PROMPT_TEMPLATE = """
                Use the pieces of information provided in the context to answer user's question.
                If you dont know the answer, just say that you dont know, dont try to make up an answer. 
                Dont provide anything out of the given context

                Context: {context}
                Question: {question}

                Start the answer directly. No small talk please.
                """

prompt_template = PromptTemplate.from_template(CUSTOM_PROMPT_TEMPLATE)

# Define the state with TypedDict
class State(TypedDict):
    question: str
    context: List[Document]
    answer: str

# Define application steps
def retrieve_documents(state: State) -> State:
    """Retrieve relevant documents from the vector store based on the question."""
    
    retrived_docs = vector_store.similarity_search(state["question"], k=1)
    return {"context": retrived_docs}

def generate_answer(state: State):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = prompt_template.invoke({"context": docs_content, "question": state["question"]})
    response = llm.invoke(messages)
    return {"answer": response}

# Create the state graph
graph_builder = StateGraph(State).add_sequence([retrieve_documents, generate_answer])
graph_builder.add_edge(START, "retrieve_documents")
graph = graph_builder.compile()

response = graph.invoke({
    "question": "Who is Langgraph?",})
print("Answer:", response["answer"].content)