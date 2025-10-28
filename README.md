#  ScholarAI: Transformer Architecture Expert (RAG Chatbot)

##  Project Overview

ScholarAI is a Retrieval-Augmented Generation (RAG) chatbot designed to function as an expert assistant on the Transformer architecture and related AI models (BERT, GPT, ViT). It provides accurate, source-backed answers by searching a curated knowledge base of research papers.

This project demonstrates a robust, production-ready, multi-cloud architecture:
* **Backend (API & RAG):** Python FastAPI/LangChain, containerized with Docker, deployed on AWS EC2.
* **Frontend (UI):** Static HTML/JavaScript, deployed on Vercel.
* **CI/CD:** Automated using GitHub Actions for continuous deployment.

##  Technical Achievement Checklist

This project fulfills all core and optional requirements of the machine task:

###  Architecture and Data

* **FAISS Vector Store:** Knowledge base built from 4 major public research papers (e.g., Attention Is All You Need).
* **LLM Integration:** Gemini-1.5 Flash integrated via LangChain's `create_retrieval_chain`.
* **API / Frontend:** Functional `/chat` endpoint and user-interactive Web UI.

###  Additional Features

* **Conversational Memory:** Implemented using a history-aware retriever.
* **Source Tracking:** Source filenames (e.g., bert_paper.pdf) returned in the API response for full transparency.

##  Local Setup and Usage Guide

### Prerequisites

* Python 3.10+
* Docker Desktop (Installed and Running)
* Google Gemini API Key

### Installation

1. **Clone the Repository:**
```bash
git clone <your-repo-url>
cd rag-chatbot-project
```

2. **Create and Activate Virtual Environment:**
```bash
python -m venv venv
source venv/bin/activate
```

3. **Install Dependencies:**
```bash
pip install -r requirements.txt
```

### Configuration and Ingestion

1. **Configure API Key:** Create a file named `.env` in the project root and add your Gemini API key:
```
GOOGLE_API_KEY="YOUR_GEMINI_API_KEY_HERE"
```

2. **Add Data:** Ensure your PDF research papers are placed in the `data/` directory.

3. **Build Vector Store:** Run the ingestion script to create the knowledge base (this generates the `vectorstore/` folder):
```bash
python scripts/ingest.py
```

### Running Locally (Backend Only)

Launch the FastAPI application with Uvicorn.
```bash
uvicorn app.main:app --reload
```

* **Access Docs:** You can test the interactive API documentation at `http://127.0.0.1:8000/docs`.

##  Deployment Overview (AWS & Vercel)

### Deployment Process

The CI/CD process automatically deploys the application:

1. **Build:** The Dockerfile builds the container image, running `scripts/ingest.py` to bake the FAISS vector store inside the image.
2. **Push:** The image is pushed to Amazon ECR.
3. **Deploy:** GitHub Actions connects to the EC2 instance, pulls the new image, stops the old container, and starts the new one.
   * **Networking:** The container is accessed via the public Port 80, which maps to the container's internal Port 8080.

### Frontend Connectivity

* **Vercel Deployment:** The static UI code from the `frontend/` directory is hosted on Vercel.
* **CORS:** The FastAPI backend (`app/main.py`) uses CORSMiddleware to explicitly allow requests from the Vercel domain, preventing browser security errors.
* **Connection:** The JavaScript in `frontend/index.html` must be configured with the absolute public URL of the EC2 instance (e.g., `http://[EC2_PUBLIC_IP]`).

##  Project Structure

This is the project's final modular file structure:

```
rag-chatbot-project/
├── frontend/           # Vercel deployment source (HTML/JS)
├── app/
│   ├── static/         # Empty folder for server stability
│   ├── core.py         # Core RAG chain setup
│   └── main.py         # FastAPI endpoints and server config
├── data/               # Source PDF files
├── scripts/
│   └── ingest.py       # Vector store builder
├── .github/workflows/  # CI/CD pipeline definition
└── Dockerfile          # Container build instructions
```
