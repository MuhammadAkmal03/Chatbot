# scripts/ingest.py

import os
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Define constants for paths
DATA_PATH = 'data/'
DB_FAISS_PATH = 'vectorstore/db_faiss'

def create_vector_db():
    """
    Creates a FAISS vector database from PDF documents in the data directory.
    """
    start_time = time.time()
    
    # Load all PDF documents from the specified directory
    pdf_files = [f for f in os.listdir(DATA_PATH) if f.endswith('.pdf')]
    if not pdf_files:
        print("No PDF files found in the 'data' directory.")
        return

    print(f"Loading {len(pdf_files)} PDF(s)...")
    all_documents = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(os.path.join(DATA_PATH, pdf_file))
        all_documents.extend(loader.load())
    
    print(f"Total pages loaded: {len(all_documents)}")

    # Split the documents into smaller chunks for better retrieval
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(all_documents)
    print(f"Split documents into {len(docs)} chunks.")

    # Create embeddings using a Hugging Face model
    embeddings = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        model_kwargs={'device': 'cpu'}
    )
    print("Embedding model loaded.")

    # Create the FAISS vector store and save it locally
    print("Creating FAISS vector store... This may take a few minutes.")
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(DB_FAISS_PATH)
    
    end_time = time.time()
    print(f"Vector store created and saved at: {DB_FAISS_PATH}")
    print(f"Time taken: {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    create_vector_db()