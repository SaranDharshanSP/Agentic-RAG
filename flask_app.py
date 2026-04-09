"""Flask backend for Agentic RAG system with Azure OpenAI + FAISS.

Run: python flask_app.py
"""

import os
import json
import uuid
import hashlib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from openai import AzureOpenAI
import faiss
import io

load_dotenv()

app = Flask(__name__)
CORS(app)

# ─── Azure OpenAI Client (NIQ CIS) ───
_llm_instance = None

def get_llm_client() -> AzureOpenAI:
    """Get or create the AzureOpenAI singleton client."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = AzureOpenAI(
            azure_endpoint=os.getenv("cis_llm_endpoint"),
            api_key=os.getenv("cis_llm_apikey"),
            api_version=os.getenv("cis_llm_apiversion"),
            default_headers={
                "X-NIQ-CIS-Consumer": os.getenv("cis_llm_consumer_id"),
            },
        )
    return _llm_instance

# ─── Configuration ───
DEPLOYMENT = os.getenv("CIS_LLM_4_DOT_1_DEPLOYMENT", "AskArthur-Discover-gpt-4.1")
EMBEDDING_DIM = 384  # Using simple hash-based embeddings

# ─── Simple Embedding Function (no external ML libs needed) ───
def get_text_embedding(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Generate a simple deterministic embedding using hashing.
    This avoids heavy ML dependencies while still enabling semantic-ish search.
    """
    # Normalize text
    text = text.lower().strip()
    
    # Create embedding using character n-grams
    embedding = np.zeros(dim, dtype='float32')
    
    # Use overlapping word windows to capture some semantic info
    words = text.split()
    for i, word in enumerate(words):
        # Hash each word and its neighbors
        context = " ".join(words[max(0, i-1):min(len(words), i+2)])
        h = hashlib.md5(context.encode()).hexdigest()
        for j in range(0, min(len(h), dim), 2):
            idx = int(h[j:j+2], 16) % dim
            embedding[idx] += 1.0
    
    # Normalize
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    
    return embedding.astype('float32')

print("✅ Using lightweight hash-based embeddings (no ML dependencies)")

# ─── FAISS Vector Store ───
class FAISSVectorStore:
    """Simple FAISS-based vector store for document retrieval."""
    
    def __init__(self, dimension=384):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.documents = []  # List of {"content": str, "source": str}
    
    def add_document(self, content: str, source: str = "unknown"):
        """Add a document to the store (chunks it automatically)."""
        chunks = self._chunk_text(content)
        for chunk in chunks:
            embedding = get_text_embedding(chunk, self.dimension)
            self.index.add(np.array([embedding]))
            self.documents.append({"content": chunk, "source": source})
        return len(chunks)
    
    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> list:
        """Split text into overlapping chunks."""
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        return chunks if chunks else [text]
    
    def search(self, query: str, top_k: int = 3) -> list:
        """Search for similar documents using FAISS."""
        if len(self.documents) == 0:
            return []
        query_embedding = get_text_embedding(query, self.dimension)
        k = min(top_k, len(self.documents))
        distances, indices = self.index.search(np.array([query_embedding]), k)
        results = []
        for i, idx in enumerate(indices[0]):
            if 0 <= idx < len(self.documents):
                doc = self.documents[idx]
                results.append({
                    "content": doc["content"],
                    "source": doc["source"],
                    "score": float(1 / (1 + distances[0][i])),
                })
        return results
    
    def clear(self):
        """Clear all documents."""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []
    
    def get_stats(self):
        """Get store statistics."""
        return {
            "total_chunks": len(self.documents),
            "sources": list(set(d["source"] for d in self.documents)),
        }

# Initialize FAISS vector store
vector_store = FAISSVectorStore(dimension=EMBEDDING_DIM)

# In-memory conversation store
conversation_memory = {}


def call_llm(messages: list, temperature: float = 0.3, max_tokens: int = 2048) -> dict:
    """Call Azure OpenAI LLM."""
    try:
        client = get_llm_client()
        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {
            "content": response.choices[0].message.content,
            "model": DEPLOYMENT,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            }
        }
    except Exception as e:
        return {"error": str(e)}


def route_query(query: str) -> tuple:
    """Determine how to handle the query: direct, retrieve, or tool."""
    
    # Get info about loaded documents to help routing
    stats = vector_store.get_stats()
    doc_sources = stats.get("sources", [])
    has_documents = stats.get("total_chunks", 0) > 0
    
    # Build context about available documents
    doc_context = ""
    if has_documents:
        doc_context = f"\n\nAvailable documents in knowledge base ({stats['total_chunks']} chunks): {', '.join(doc_sources[:10])}"
    
    routing_prompt = f"""Analyze this query and decide the best approach:

Query: "{query}"
{doc_context}

Routes:
1. "direct" - ONLY for: greetings, chitchat, asking what you can do, very general questions NOT related to any specific topic
2. "retrieve" - Use when: asking about specific topics, companies, technologies, scientific concepts, or anything that MIGHT be in the uploaded documents. PREFER this route when documents are available.
3. "tool" - ONLY for: mathematical calculations (sqrt, +, -, *, /), current date/time queries

IMPORTANT: If the query asks about ANY specific topic (bacteria, biotechnology, companies, AI, etc.) and documents are available, use "retrieve" to check the knowledge base first.

Respond with JSON only: {{"route": "direct|retrieve|tool", "reason": "brief explanation"}}"""

    result = call_llm([
        {"role": "system", "content": "You are a routing agent. When documents are available, prefer 'retrieve' for any topic-specific questions. Respond only with valid JSON."},
        {"role": "user", "content": routing_prompt}
    ], temperature=0.1, max_tokens=100)
    
    if "error" in result:
        return "direct", result["error"]
    
    try:
        decision = json.loads(result["content"])
        return decision.get("route", "direct"), decision.get("reason", "")
    except:
        return "direct", "Could not parse routing decision"


def retrieve_context(query: str) -> tuple:
    """Retrieve relevant documents from FAISS vector store."""
    results = vector_store.search(query, top_k=3)
    
    if not results:
        return [], "No documents found in store"
    
    sources = [r["source"] for r in results]
    context = "\n\n---\n\n".join([
        f"[{r['source']} | Score: {r['score']:.2f}]\n{r['content']}" for r in results
    ])
    
    return sources, context


def execute_tool(query):
    """Execute simple tools based on query."""
    import math
    import datetime
    
    query_lower = query.lower()
    
    # Calculator
    if any(op in query for op in ['+', '-', '*', '/', 'sqrt', 'square', 'calculate']):
        try:
            # Extract numbers and operation
            for word in query.split():
                try:
                    if 'sqrt' in query_lower:
                        num = float(''.join(c for c in query if c.isdigit() or c == '.'))
                        return f"√{num} = {math.sqrt(num):.4f}"
                except:
                    pass
            # Try direct eval for simple expressions
            expr = ''.join(c for c in query if c.isdigit() or c in '+-*/.() ')
            if expr.strip():
                result = eval(expr)
                return f"Result: {result}"
        except:
            pass
    
    # Date/Time
    if any(word in query_lower for word in ['time', 'date', 'today', 'now']):
        now = datetime.datetime.now()
        return f"Current date/time: {now.strftime('%Y-%m-%d %H:%M:%S (%A)')}"
    
    return "Tool execution not applicable for this query"


def generate_answer(query, route, context=None, tool_output=None, sources=None):
    """Generate the final answer based on route and available context."""
    
    if route == "retrieve" and context:
        system_prompt = """You are a helpful AI assistant with access to a knowledge base.
Answer based on the provided context. If the context doesn't have enough info, say so.
Cite your sources."""
        user_content = f"""Context:
{context}

Question: {query}

Provide a helpful answer based on the context."""
    
    elif route == "tool" and tool_output:
        system_prompt = "You are a helpful assistant. Use the tool output to answer."
        user_content = f"""Tool Output: {tool_output}

Question: {query}

Provide a clear answer using the tool result."""
    
    else:
        system_prompt = "You are a helpful AI assistant. Be concise and accurate."
        user_content = query
    
    result = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ])
    
    return result


def evaluate_answer(query, answer, route):
    """Self-evaluate the answer quality."""
    eval_prompt = f"""Rate this AI answer on a scale of 0.0 to 1.0:

Question: {query}
Answer: {answer}
Method: {route}

Consider: relevance, accuracy, completeness, clarity.
Respond with JSON only: {{"confidence": 0.X, "reason": "brief explanation"}}"""

    result = call_llm([
        {"role": "system", "content": "You are a strict evaluator. Respond only with valid JSON."},
        {"role": "user", "content": eval_prompt}
    ], temperature=0.1, max_tokens=100)
    
    if "error" in result:
        return 0.5, "Evaluation failed"
    
    try:
        evaluation = json.loads(result["content"])
        return float(evaluation.get("confidence", 0.5)), evaluation.get("reason", "")
    except:
        return 0.5, "Could not parse evaluation"


# ─── Routes ───

@app.route('/')
def index():
    return jsonify({
        "name": "Agentic RAG API (Flask)",
        "version": "1.0.0",
        "endpoints": {
            "POST /api/chat": "Full agent pipeline",
            "POST /api/ingest": "Add document to store",
            "GET /api/documents": "List all documents",
            "GET /api/health": "Health check",
            "GET /api/test-llm": "Test LLM connection",
        }
    })


@app.route('/api/health')
def health():
    stats = vector_store.get_stats()
    return jsonify({
        "status": "healthy",
        "model": DEPLOYMENT,
        "embedding_model": "hash-based",
        "vector_store": "FAISS",
        "documents": stats["total_chunks"],
        "sources": stats["sources"],
    })


@app.route('/api/test-llm')
def test_llm():
    """Test the Azure OpenAI connection."""
    result = call_llm([
        {"role": "user", "content": "Say 'Hello, Azure OpenAI is working!' in exactly those words."}
    ], max_tokens=30)
    
    if "error" in result:
        return jsonify({"success": False, "error": result["error"]}), 500
    
    return jsonify({
        "success": True,
        "response": result["content"],
        "model": result["model"],
    })


@app.route('/api/chat', methods=['POST'])
def chat():
    """Main chat endpoint - runs the full agentic pipeline."""
    data = request.json
    query = data.get("query", "")
    session_id = data.get("session_id", str(uuid.uuid4()))
    
    if not query:
        return jsonify({"error": "No query provided"}), 400
    
    reasoning_steps = []
    
    # Step 1: Route the query
    route, route_reason = route_query(query)
    reasoning_steps.append(f"🧭 Router → {route}: {route_reason}")
    
    # Step 2: Execute based on route
    context = None
    tool_output = None
    sources = []
    
    if route == "retrieve":
        sources, context = retrieve_context(query)
        if sources:
            reasoning_steps.append(f"📚 Retriever → Found {len(sources)} sources: {', '.join(sources[:3])}")
        else:
            reasoning_steps.append("📚 Retriever → No relevant documents found, falling back to general knowledge")
    
    elif route == "tool":
        tool_output = execute_tool(query)
        reasoning_steps.append(f"🔧 Tool → Executed: {tool_output}")
    
    else:
        reasoning_steps.append("💬 Direct → Answering from general knowledge")
    
    # Step 3: Generate answer
    result = generate_answer(query, route, context, tool_output, sources)
    
    if "error" in result:
        return jsonify({
            "query": query,
            "answer": f"Error: {result['error']}",
            "confidence": 0.0,
            "route": route,
            "sources": [],
            "reasoning_steps": reasoning_steps + [f"❌ Error: {result['error']}"],
            "session_id": session_id,
        })
    
    answer = result["content"]
    reasoning_steps.append(f"✍️ Generator → Created answer ({len(answer)} chars)")
    
    # Step 4: Evaluate
    confidence, eval_reason = evaluate_answer(query, answer, route)
    reasoning_steps.append(f"📊 Evaluator → Confidence: {confidence:.2f} - {eval_reason}")
    
    # Save to memory
    if session_id not in conversation_memory:
        conversation_memory[session_id] = []
    conversation_memory[session_id].append({
        "query": query,
        "answer": answer,
        "route": route,
        "confidence": confidence,
    })
    
    return jsonify({
        "query": query,
        "answer": answer,
        "confidence": confidence,
        "route": route,
        "sources": sources,
        "tool_output": tool_output,
        "reasoning_steps": reasoning_steps,
        "session_id": session_id,
        "model": DEPLOYMENT,
    })


@app.route('/api/ingest', methods=['POST'])
def ingest():
    """Add a document to the FAISS vector store."""
    data = request.json
    content = data.get("content", "")
    source = data.get("source", f"doc_{len(vector_store.documents)+1}")
    
    if not content:
        return jsonify({"error": "No content provided"}), 400
    
    num_chunks = vector_store.add_document(content, source)
    stats = vector_store.get_stats()
    
    return jsonify({
        "message": f"Document '{source}' added successfully",
        "chunks_created": num_chunks,
        "total_documents": stats["total_chunks"],
    })


@app.route('/api/documents')
def list_documents():
    """List all documents in the FAISS store."""
    stats = vector_store.get_stats()
    return jsonify({
        "count": stats["total_chunks"],
        "sources": stats["sources"],
        "documents": [
            {"source": d["source"], "preview": d["content"][:100] + "..."}
            for d in vector_store.documents[:20]
        ]
    })


@app.route('/api/search', methods=['POST'])
def search_documents():
    """Direct similarity search in FAISS vector store."""
    data = request.json
    query = data.get("query", "")
    top_k = data.get("top_k", 3)
    
    if not query:
        return jsonify({"error": "No query provided"}), 400
    
    results = vector_store.search(query, top_k=top_k)
    
    return jsonify({
        "query": query,
        "results": results,
        "count": len(results),
        "total_documents": vector_store.get_stats()["total_chunks"]
    })


@app.route('/api/memory/<session_id>')
def get_memory(session_id):
    """Get conversation history for a session."""
    history = conversation_memory.get(session_id, [])
    return jsonify({
        "session_id": session_id,
        "message_count": len(history),
        "messages": history,
    })


@app.route('/api/ingest-pdf', methods=['POST'])
def ingest_pdf():
    """Ingest a PDF file into the FAISS vector store."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return jsonify({"error": "pypdf not installed. Run: pip install pypdf"}), 500
    
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400
    
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({"error": "File must be a PDF"}), 400
    
    try:
        # Read PDF
        pdf_bytes = file.read()
        pdf_file = io.BytesIO(pdf_bytes)
        reader = PdfReader(pdf_file)
        
        # Extract text from all pages
        text_content = []
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text.strip():
                text_content.append(text)
        
        if not text_content:
            return jsonify({"error": "No text found in PDF"}), 400
        
        # Combine all pages
        full_text = "\n\n".join(text_content)
        
        # Add to vector store
        source = file.filename
        num_chunks = vector_store.add_document(full_text, source)
        stats = vector_store.get_stats()
        
        return jsonify({
            "message": f"PDF '{source}' ingested successfully",
            "pages": len(reader.pages),
            "chunks_created": num_chunks,
            "total_documents": stats["total_chunks"],
        })
    
    except Exception as e:
        return jsonify({"error": f"Failed to process PDF: {str(e)}"}), 500


@app.route('/api/ingest-sample', methods=['POST'])
def ingest_sample():
    """Load sample documents for demo."""
    samples = [
        {
            "source": "agentic-rag-overview",
            "content": """Agentic RAG (Retrieval-Augmented Generation) goes beyond simple "retrieve and generate" 
by introducing an autonomous agent that can reason, plan, and take actions. Unlike traditional RAG which 
blindly retrieves documents, an Agentic RAG system can: 1) Route intelligently - decide whether to answer 
directly, retrieve from knowledge base, or use a tool. 2) Self-evaluate - score its own answer confidence 
and retry if quality is low. 3) Use tools - execute calculations, search the web, or call APIs. 
4) Maintain memory - remember conversation context across turns. The key components include: an LLM for reasoning,
a vector database (like FAISS) for semantic search, an embedding model, and an orchestration layer."""
        },
        {
            "source": "nielseniq-overview",
            "content": """NielsenIQ (NIQ) is a global consumer intelligence company delivering the most complete 
understanding of consumer buying behavior. Key Products: Discover Platform - full market measurement across 
all retail channels with real-time data analytics. Omnishopper - cross-channel shopper behavior insights. 
Brand Health - brand tracking and health metrics. Technical Architecture runs on Azure cloud: Data Ingestion 
via Azure Data Factory, Storage on Azure Data Lake Gen2, Compute via Azure Databricks, AI/ML through Azure 
Machine Learning and Azure OpenAI. NIQ covers 90+ markets globally, 900,000+ retail stores measured."""
        },
        {
            "source": "faiss-guide",
            "content": """FAISS (Facebook AI Similarity Search) is a library for efficient similarity search 
and clustering of dense vectors. Key features: Extremely fast similarity search even with billions of vectors, 
supports both CPU and GPU, multiple index types for speed/accuracy tradeoffs, open source and free. 
Common index types: IndexFlatL2 for exact L2 distance search, IndexFlatIP for inner product (cosine), 
IndexIVFFlat for approximate search. FAISS is ideal for RAG systems because it efficiently searches through 
thousands of document embeddings in milliseconds, perfect for real-time question answering applications."""
        }
    ]
    
    added = 0
    existing_sources = [d["source"] for d in vector_store.documents]
    for doc in samples:
        if doc["source"] not in existing_sources:
            chunks = vector_store.add_document(doc["content"], doc["source"])
            added += chunks
    
    stats = vector_store.get_stats()
    return jsonify({
        "message": f"Sample documents loaded ({added} new chunks)",
        "total_documents": stats["total_chunks"],
        "sources": stats["sources"]
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Agentic RAG Flask Backend (Azure OpenAI + FAISS)")
    print("="*60)
    print(f"✅ Model: {DEPLOYMENT}")
    print(f"✅ Embedding: hash-based (lightweight)")
    print(f"✅ Vector Store: FAISS")
    stats = vector_store.get_stats()
    print(f"📄 Documents: {stats['total_chunks']} chunks")
    print("\n🌐 Starting server at http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)
