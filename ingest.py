from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import numpy as np
from langchain_chroma import Chroma

load_dotenv()

# Load data file
loader = PyPDFLoader("data/rbc_annual_report_2025.pdf")
pages = loader.load()
print(f"Loaded {len(pages)} pages")

# Chuck the file
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 800,
    chunk_overlap=150
)
chunks = splitter.split_documents(pages)

# Embed chunk
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Store embeddigns in ChromaDB
print("Embedding and storing chunks... (this may take ~30 seconds)")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="rbc_docs",
    persist_directory="chroma_db"
)

print(f"Stored {vectorstore._collection.count()} chunks in ChromaDB")