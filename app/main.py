# app/main.py (Updated Version)

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Tuple
from app.core import create_rag_chain
import uvicorn
from langchain_core.messages import HumanMessage, AIMessage

# Initialize FastAPI app
app = FastAPI(
    title="RAG Chatbot API for Research Papers",
    description="An API for querying a chatbot specialized in Transformer-based AI research papers.",
    version="1.0.0"
)

# Pydantic model for the request body, now with history
class QueryRequest(BaseModel):
    question: str
    chat_history: List[Tuple[str, str]] = []

# Pydantic model for the response body, now with history
class QueryResponse(BaseModel):
    answer: str
    source_documents: list[dict]
    chat_history: List[Tuple[str, str]]

# Create the RAG chain on startup
try:
    chain = create_rag_chain()
except FileNotFoundError as e:
    print(f"Error during startup: {e}")
    chain = None

@app.post("/chat", response_model=QueryResponse)
async def chat_with_bot(request: QueryRequest):
    """
    Accepts a user question and conversation history, and returns a context-aware response.
    """
    if chain is None:
        raise HTTPException(
            status_code=503,
            detail="Vector store not initialized. Please run 'scripts/ingest.py' first."
        )

    # Convert the chat history from tuples to LangChain's message objects
    chat_history_for_chain = []
    for human, ai in request.chat_history:
        chat_history_for_chain.append(HumanMessage(content=human))
        chat_history_for_chain.append(AIMessage(content=ai))

    # Invoke the RAG chain
    result = chain.invoke({
        'input': request.question,
        'chat_history': chat_history_for_chain
    })
    
    # Update the chat history with the new interaction
    updated_history = request.chat_history + [(request.question, result['answer'])]

    # Format source documents
    source_documents = []
    if 'context' in result and result['context']:
        for doc in result['context']:
            source_info = {
                "filename": os.path.basename(doc.metadata.get('source', 'N/A')),
                "page_content_preview": doc.page_content[:250] + "..."
            }
            source_documents.append(source_info)

    return QueryResponse(
        answer=result['answer'], 
        source_documents=source_documents,
        chat_history=updated_history
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)