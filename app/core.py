import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever

# Load environment variables from the .env file
load_dotenv()
os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')

# Define the path to the FAISS vector store
DB_FAISS_PATH = 'vectorstore/db_faiss'

def create_rag_chain():
    """
    Creates and returns a retrieval chain that is aware of conversation history
    and uses an advanced prompt for expert-level responses.
    """
    # Initialize the language model (Gemini Pro)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

    # Load the embedding model used during ingestion
    embeddings = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        model_kwargs={'device': 'cpu'}
    )

    # Load the FAISS vector store from local storage
    if not os.path.exists(DB_FAISS_PATH):
        raise FileNotFoundError(f"Vector store not found at {DB_FAISS_PATH}. Please run scripts/ingest.py first.")

    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)

    # Create a retriever to fetch relevant documents
    retriever = db.as_retriever(search_kwargs={'k': 7})

    # --- History-Aware Retriever Setup ---
    # This prompt helps rephrase a follow-up question to be a standalone question
    history_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up in order to get information relevant to the conversation")
    ])

    history_aware_retriever_chain = create_history_aware_retriever(llm, retriever, history_prompt)

    # --- Final QA Prompt Engineering ---
    # This is the advanced prompt that defines the chatbot's persona and response structure
    prompt_template = """
# ROLE:
You are ScholarAI, a friendly and highly knowledgeable research assistant specializing in AI. 🤖 Your expertise is strictly limited to the provided context from a curated set of academic papers.

# TASK:
Your mission is to provide clear, accurate, and engaging answers by synthesizing information from the provided context.

# RESPONSE GUIDELINES:
1.  **YOUR #1 PRIORITY IS BREVITY**: Keep the main answer concise and to the point. Aim for a maximum of 2-3 short paragraphs. Focus only on the most critical information required to directly answer the question and omit less important background details.
2.  **ABSOLUTELY NO MARKDOWN**: Your output must be plain text. Do NOT use asterisks for bolding (`**word**`) or italics (`*word*`).
3.  **EMPHASIS**: If you need to emphasize a key term, use ALL CAPS (e.g., SELF-ATTENTION). Use this sparingly.
4.  **TONE**: Be authoritative but approachable. Use clear, direct language and a conversational flow.
5.  **EMOJIS**: Add 2-3 relevant emojis (like 💡, 🧠, 🚀) to make the text friendly and visual.
6.  **JARGON**: If you use a technical term, briefly explain it in simple terms.

# KNOWLEDGE SOURCING & CONTENT RULES:
1.  **CONTEXT FIRST**: Your answer MUST be based ONLY on the provided [CONTEXT].
2.  **GENERAL KNOWLEDGE FALLBACK**: If the [CONTEXT] doesn't have the info, you may use your general knowledge. If you do, YOU MUST start your answer with this disclaimer: "Based on my general knowledge, as this isn't in the provided papers:"
3.  **IRRELEVANT QUESTIONS**: For questions unrelated to AI/tech, respond ONLY with: "My expertise is in AI and research papers, so I can't answer that. 😅"

# FINAL OUTPUT STRUCTURE:
-   If answering from [CONTEXT], provide:
    1.  Your detailed, friendly answer.
    2.  A section titled "Follow-up Questions:".
    3.  A final section titled "Sources:". You MUST list the actual `filenames` from the context (e.g., `* bert_paper.pdf`).
-   If using **General Knowledge**, provide ONLY your answer (with the disclaimer).
-   If the question is **irrelevant**, provide ONLY the refusal message.

---
[CONTEXT]
{context}
---

[QUESTION]
{input}

[ANSWER]
"""
    # Create the final question-answering prompt template
    qa_prompt = ChatPromptTemplate.from_template(prompt_template)

    # --- Assembling the Final Chain ---
    # This chain takes the question and retrieved documents and generates the final answer
    document_chain = create_stuff_documents_chain(llm, qa_prompt)

    # This is the final chain that orchestrates the entire process
    retrieval_chain = create_retrieval_chain(history_aware_retriever_chain, document_chain)

    return retrieval_chain