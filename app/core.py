# app/core.py

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Corrected chain imports from their specific modules
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever

# Load environment variables from .env file
load_dotenv()
os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')

# Define constants
DB_FAISS_PATH = 'vectorstore/db_faiss'

def create_rag_chain():
    """
    Creates and returns a retrieval chain that is aware of conversation history.
    """
    # 1. Initialize the LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

    # 2. Load the embeddings model
    embeddings = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        model_kwargs={'device': 'cpu'}
    )
    
    # 3. Load the FAISS vector store
    if not os.path.exists(DB_FAISS_PATH):
        raise FileNotFoundError(f"Vector store not found at {DB_FAISS_PATH}. Please run scripts/ingest.py first.")
    
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # 4. Create the retriever
    retriever = db.as_retriever(search_kwargs={'k': 7})
    
    # 5. Create a history-aware retriever chain
    history_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation")
    ])
    
    history_aware_retriever_chain = create_history_aware_retriever(llm, retriever, history_prompt)

    # 6. Create the main conversation chain prompt
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the user's question based on the below context:\n\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
    ])
    
    # 7. Create the document chain
    document_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # 8. Create the final retrieval chain
    retrieval_chain = create_retrieval_chain(history_aware_retriever_chain, document_chain)
    
    return retrieval_chain