import os
import json
from typing import List, Dict, Any, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

import google.generativeai as genai


class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None


# Simple in-memory conversation store: { session_id: [ {role, content} ] }
SESSION_HISTORY: Dict[str, List[Dict[str, str]]] = {}
MAX_TURNS = int(os.getenv("MEMORY_MAX_TURNS", "6"))


def init_dependencies() -> tuple[HuggingFaceEmbeddings, PineconeVectorStore]:
    load_dotenv()

    pinecone_index = os.getenv("PINECONE_INDEX") or os.getenv("PINECONE_INDEX_NAME")
    if not pinecone_index:
        raise RuntimeError("PINECONE_INDEX or PINECONE_INDEX_NAME must be set")

    # Embeddings
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    # Vector store
    vectorstore = PineconeVectorStore(index_name=pinecone_index, embedding=embeddings)
    return embeddings, vectorstore


def configure_gemini() -> None:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY must be set in environment")
    genai.configure(api_key=api_key)


app = FastAPI(title="PMC RAG Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embeddings, vectorstore = init_dependencies()
configure_gemini()

# Serve static files if folder exists
if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


def build_rag_prompt(question: str, docs: List[Dict[str, Any]], history: List[Dict[str, str]]) -> str:
    context_chunks = []
    for d in docs:
        meta = d.get("metadata", {})
        context_chunks.append(
            f"Department: {meta.get('department','')}; Service: {meta.get('service','')}\n"
            f"Text: {d.get('page_content','')}"
        )
    context_text = "\n\n".join(context_chunks)

    # Convert history to readable transcript
    history_lines: List[str] = []
    for turn in history[-MAX_TURNS:]:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        prefix = "User" if role == "user" else "Assistant"
        history_lines.append(f"{prefix}: {content}")
    history_text = "\n".join(history_lines)

    system = (
        "You are a helpful assistant for Pune Municipal Corporation services. "
        "Use the provided context and recent chat history to answer. If the answer is not in the context, say you don't have that information and suggest contacting PMC or visiting their official site. "
        "Respond concisely and list required documents when relevant. "
        "When listing items (e.g., required documents), output them as a clear numbered list with each item on its own line."
    )
    return (
        f"{system}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Recent chat history:\n{history_text}\n\n"
        f"User question: {question}\n"
        f"Answer:"
    )


def build_retrieval_query(question: str, history: List[Dict[str, str]]) -> str:
    """Expand short or referential follow-ups using recent user turns for better retrieval."""
    q = question.strip()
    # If very short or contains referential terms, prepend last user turn
    referential_tokens = {"it", "this", "that", "those", "these", "they", "star", "non-star"}
    is_short = len(q.split()) <= 4
    contains_ref = any(tok in q.lower() for tok in referential_tokens)
    last_user_turns: List[str] = [t.get("content", "") for t in history if t.get("role") == "user"]
    if (is_short or contains_ref) and last_user_turns:
        context_seed = last_user_turns[-1]
        # Optionally include one more previous user turn
        if len(last_user_turns) >= 2:
            context_seed = last_user_turns[-2] + ". " + context_seed
        q = f"Follow-up to: {context_seed}. Question: {question}"

    # Simple normalization for common intents
    norm_map = {
        "new water connection": "New/ Reconnect Water Connection",
        "water connection": "New/ Reconnect Water Connection",
        "fire noc for hotels": "NOC For Hotels",
    }
    for k, v in norm_map.items():
        if k in q.lower():
            q += f" ({v})"
    return q


def multi_query_expand(question: str, model_name: str, n: int = 4) -> List[str]:
    """Use Gemini to generate diverse reformulations of the question for robust retrieval."""
    try:
        model = genai.GenerativeModel(model_name)
        prompt = (
            "Generate "
            f"{n} alternative search queries that are semantically diverse for retrieving municipal service document requirements. "
            "Be concise, no numbering, one query per line. Original question: "
            f"{question}"
        )
        resp = model.generate_content(prompt)
        text = resp.text or ""
        variants = [ln.strip("- • \t").strip() for ln in text.split("\n") if ln.strip()]
        return variants[:n]
    except Exception:
        return []


def retrieve_documents(question: str, history: List[Dict[str, str]], vs: PineconeVectorStore) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Generalized retrieval: follow-up aware + multi-query expansion + MMR/dedup + light re-ranking."""
    # Seeds
    base = build_retrieval_query(question, history)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    num_exp = int(os.getenv("RAG_NUM_EXPANSIONS", "4"))
    expansions = multi_query_expand(base, model_name, n=num_exp)
    seeds = [question, base] + expansions

    # Search and collect
    seen_keys: set[str] = set()
    collected: List[Dict[str, Any]] = []
    retriever_k = int(os.getenv("RETRIEVER_K", "10"))
    final_k = int(os.getenv("RAG_FINAL_K", "8"))
    for s in seeds:
        try:
            # Prefer MMR if available; fallback to similarity_search
            docs = []
            try:
                docs = vs.max_marginal_relevance_search(s, k=retriever_k)
            except Exception:
                docs = vs.similarity_search(s, k=retriever_k)
            for d in docs:
                meta = d.metadata or {}
                key = f"{meta.get('department','')}|{meta.get('service','')}|{hash(d.page_content)}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                collected.append({"page_content": d.page_content, "metadata": meta})
        except Exception:
            continue

    # Lightweight re-ranking: prefer items whose department/service tokens appear in the original question
    qlow = question.lower()
    def score(item: Dict[str, Any]) -> int:
        meta = item.get("metadata", {})
        score_val = 0
        for field in ("department", "service"):
            val = str(meta.get(field, "")).lower()
            if val and any(tok in qlow for tok in val.split()):
                score_val += 1
        # prefer water/fire/tree/health keywords matches
        for hint in ("water", "fire", "tree", "health", "skysign", "ptax", "drainage", "encroachment"):
            if hint in qlow and hint in str(meta).lower():
                score_val += 1
        return score_val

    collected.sort(key=score, reverse=True)
    return collected[:final_k], seeds


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.query:
        raise HTTPException(status_code=400, detail="Query is required")

    session_id = req.session_id or "default"
    history = SESSION_HISTORY.get(session_id, [])

    # Generalized retrieval pipeline
    docs_payload, used_queries = retrieve_documents(req.query, history, vectorstore)

    # Build prompt with history
    prompt = build_rag_prompt(req.query, docs_payload, history)

    # Gemini 2.0 Flash
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    model = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt)
    text = response.text if hasattr(response, "text") else str(response)

    # Update memory
    history.append({"role": "user", "content": req.query})
    history.append({"role": "assistant", "content": text})
    SESSION_HISTORY[session_id] = history[-(MAX_TURNS * 2):]

    # Append PMC services login link when relevant
    def should_attach_portal_link(question: str, answer: str) -> bool:
        q = (question or "").lower()
        a = (answer or "").lower()
        keywords = [
            "apply", "application", "register", "registration", "renew", "renewal",
            "license", "noc", "connection", "transfer", "title transfer", "documents",
            "required documents", "procedure", "process", "how do i", "how to"
        ]
        return any(k in q for k in keywords) or any(k in a for k in keywords)

    portal_url = os.getenv("RTS_PORTAL_URL", "https://services.pmc.gov.in/login")
    if should_attach_portal_link(req.query, text):
        if portal_url not in text:
            text = f"{text}\n\nLogin to use RTS services: {portal_url}"

    return {"answer": text, "session_id": session_id}


@app.get("/", response_class=HTMLResponse)
def root():
    index_path = os.path.join(os.getcwd(), "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h3>PMC RAG Chatbot API</h3><p>Add an index.html to serve the UI.</p>")


@app.get("/debug/index_stats")
def index_stats():
    load_dotenv()
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX") or os.getenv("PINECONE_INDEX_NAME")
    if not api_key or not index_name:
        raise HTTPException(status_code=500, detail="Missing PINECONE_API_KEY or PINECONE_INDEX env vars")
    pc = Pinecone(api_key=api_key)
    try:
        idx = pc.Index(index_name)
        stats = idx.describe_index_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch index stats: {e}")
    return {"index": index_name, "stats": stats}


@app.get("/debug/search")
def debug_search(q: str):
    try:
        results = vectorstore.similarity_search(q, k=5)
        payload = [
            {"content": d.page_content, "metadata": d.metadata} for d in results
        ]
        return {"query": q, "results": payload}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


