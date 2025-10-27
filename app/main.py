import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Tuple
from app.core import create_rag_chain
from langchain_core.messages import HumanMessage, AIMessage

app = FastAPI(
    title="ScholarAI - RAG Chatbot",
    description="An API and UI for a chatbot specialized in Transformer-based AI research papers.",
    version="1.0.0"
)

# --- Setup for UI remains the same ---
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

# --- Pydantic models remain the same ---
class QueryRequest(BaseModel):
    question: str
    chat_history: List[Tuple[str, str]] = []

class QueryResponse(BaseModel):
    answer: str
    source_documents: list[dict]
    chat_history: List[Tuple[str, str]]

# --- MODIFICATION FOR LAZY LOADING ---
# We will create the chain inside the endpoint the first time it's called.
# Initialize chain as None globally.
chain = None

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/chat", response_model=QueryResponse)
async def chat_with_bot(request: QueryRequest):
    global chain  # Declare that we are modifying the global 'chain' variable

    # --- LAZY LOADING LOGIC ---
    # If the chain hasn't been created yet, create it now.
    # This will only happen on the very first API call.
    if chain is None:
        print("Initializing RAG chain for the first time...")
        try:
            chain = create_rag_chain()
            print("RAG chain initialized successfully.")
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            # Catch any other potential errors during initialization, like MemoryError
            raise HTTPException(status_code=500, detail=f"Failed to initialize RAG chain: {e}")

    # --- The rest of the logic is the same ---
    chat_history_for_chain = []
    for human, ai in request.chat_history:
        chat_history_for_chain.append(HumanMessage(content=human))
        chat_history_for_chain.append(AIMessage(content=ai))

    result = chain.invoke({
        'input': request.question,
        'chat_history': chat_history_for_chain
    })
    
    updated_history = request.chat_history + [(request.question, result['answer'])]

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