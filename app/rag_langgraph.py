from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load documents from a URL
urls = [ "https://python.langchain.com/docs/integrations/providers/"]
loader = UnstructuredURLLoader(urls=urls)   
docs = loader.load()

# Split the documents into chunks
# This is important for efficient processing and retrieval
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs_chunks = text_splitter.split_documents(docs)

print(len(docs_chunks))

# Create embeddings for the document chunks
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create a vector store using Chroma and store database locally
vector_store = Chroma.from_documents(docs_chunks, embeddings, persist_directory="./chroma_db")






