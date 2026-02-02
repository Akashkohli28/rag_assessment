import os
import sys
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# Load environment variables
load_dotenv()

def ingest_docs():
    """
    Loads product_info.txt, splits it, and creates a vector store.
    """
    
    # Check for API Key
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY not found in environment variables.")
        return

    file_path = "product_info.txt"
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return

    # 1. Load Document
    print(f"Loading {file_path}...")
    try:
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    if not docs:
        print("Error: No documents loaded. File might be empty.")
        return

    print(f"Loaded {len(docs)} document(s).")

    # 2. Split Text
    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    print(f"Created {len(splits)} chunks.")

    # 3. Create Embeddings & Store in ChromaDB
    print("Creating embeddings and storing in ChromaDB...")
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )
        print("Ingestion complete. Vector store created in ./chroma_db")
    except Exception as e:
        print(f"Error creating vector store: {e}")

if __name__ == "__main__":
    ingest_docs()
