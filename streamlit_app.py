"""
🤖 Agentic RAG Studio - Beautiful Streamlit UI
Works with Flask backend on port 5000
"""

import os
import ssl
import uuid
import httpx
import streamlit as st

# Fix SSL issues in corporate environments
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''

st.set_page_config(page_title="Agentic RAG Studio", page_icon="🤖", layout="wide")

# ─── Custom CSS ───
st.markdown("""
<style>
    .main .block-container { padding-top: 1.5rem; }
    
    /* Confidence badges */
    .confidence-high { 
        color: #ffffff; 
        background: linear-gradient(135deg, #00b09b, #96c93d);
        padding: 0.25rem 0.6rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .confidence-medium { 
        color: #ffffff; 
        background: linear-gradient(135deg, #f093fb, #f5576c);
        padding: 0.25rem 0.6rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .confidence-low { 
        color: #ffffff; 
        background: linear-gradient(135deg, #667eea, #764ba2);
        padding: 0.25rem 0.6rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    
    /* Route badges */
    .route-badge { 
        display: inline-block; 
        padding: 0.3rem 0.7rem; 
        border-radius: 14px; 
        font-size: 0.8rem; 
        font-weight: 600;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .route-direct { 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff; 
    }
    .route-retrieve { 
        background: linear-gradient(135deg, #00b09b 0%, #96c93d 100%);
        color: #ffffff; 
    }
    .route-tool { 
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        color: #ffffff; 
    }
    
    /* Reasoning steps container */
    .reasoning-container {
        background: linear-gradient(to right, #f8f9fa, #e9ecef);
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    
    /* Individual reasoning steps */
    .reasoning-step { 
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        background: #ffffff;
        border-left: 4px solid #667eea;
        border-radius: 0 8px 8px 0;
        font-family: 'Segoe UI', sans-serif;
        font-size: 0.85rem;
        color: #000000;
        box-shadow: 0 2px 4px rgba(0,0,0,0.08);
        transition: all 0.2s ease;
    }
    .reasoning-step:hover {
        box-shadow: 0 4px 8px rgba(0,0,0,0.12);
        transform: translateX(4px);
    }
    
    /* Step icons */
    .step-router { border-left-color: #667eea; }
    .step-retriever { border-left-color: #00b09b; }
    .step-generator { border-left-color: #f093fb; }
    .step-evaluator { border-left-color: #fa709a; }
    .step-tool { border-left-color: #fee140; }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = {}
if "backend_url" not in st.session_state:
    st.session_state.backend_url = "http://localhost:5000"

def get_client():
    return httpx.Client(verify=False, timeout=90.0)

def api_get(url: str):
    with get_client() as client:
        return client.get(url)

def api_post(url: str, json=None, files=None):
    with get_client() as client:
        if files:
            return client.post(url, files=files)
        return client.post(url, json=json)

def get_confidence_class(conf):
    if conf >= 0.7: return "confidence-high"
    if conf >= 0.4: return "confidence-medium"
    return "confidence-low"

def get_route_html(route):
    icons = {"direct": "💬", "retrieve": "📚", "tool": "🔧"}
    return f'<span class="route-badge route-{route}">{icons.get(route, "❓")} {route.upper()}</span>'

def format_reasoning_step(step: str) -> str:
    """Add appropriate CSS class based on step type."""
    step_lower = step.lower()
    if "router" in step_lower or "🧭" in step:
        css_class = "step-router"
    elif "retriever" in step_lower or "retrieve" in step_lower or "📚" in step:
        css_class = "step-retriever"
    elif "generator" in step_lower or "✍️" in step or "generate" in step_lower:
        css_class = "step-generator"
    elif "evaluator" in step_lower or "📊" in step or "confidence" in step_lower:
        css_class = "step-evaluator"
    elif "tool" in step_lower or "🔧" in step:
        css_class = "step-tool"
    else:
        css_class = "step-router"
    
    return f'<div class="reasoning-step {css_class}">{step}</div>'

with st.sidebar:
    st.title("🤖 Agentic RAG")
    st.caption("Intelligent RAG with reasoning")
    st.divider()
    
    # Backend URL
    st.session_state.backend_url = st.text_input("Backend URL", st.session_state.backend_url).rstrip("/")
    backend_url = st.session_state.backend_url
    
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🏥 Health", use_container_width=True):
            try:
                r = api_get(f"{backend_url}/api/health")
                st.success("✅ Connected")
                st.json(r.json())
            except Exception as e:
                st.error(f"❌ {e}")
    with col_b:
        if st.button("🧪 Test LLM", use_container_width=True):
            try:
                r = api_get(f"{backend_url}/api/test-llm")
                data = r.json()
                if data.get("success"):
                    st.success(f"✅ Azure OpenAI works!")
                else:
                    st.error(data.get("error", "Failed"))
            except Exception as e:
                st.error(f"❌ {e}")

    st.divider()
    
    # Session
    st.subheader("📊 Session")
    col1, col2 = st.columns(2)
    col1.metric("ID", st.session_state.session_id)
    col2.metric("Msgs", len(st.session_state.messages))
    
    if st.button("🔄 New Session", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.session_state.last_result = {}
        st.rerun()

    st.divider()
    
    # Documents
    st.subheader("📄 Documents")
    if st.button("📥 Load Samples", use_container_width=True):
        try:
            r = api_post(f"{backend_url}/api/ingest-sample")
            st.success(r.json().get("message", "Done!"))
        except Exception as e:
            st.error(f"❌ {e}")
    
    try:
        r = api_get(f"{backend_url}/api/documents")
        st.info(f"📚 {r.json().get('count', 0)} docs loaded")
    except:
        st.warning("⚠️ Backend offline")
    
    with st.expander("➕ Add Document"):
        doc_src = st.text_input("Source name", "my-doc")
        doc_txt = st.text_area("Content", height=80)
        if st.button("Add", use_container_width=True):
            if doc_txt:
                try:
                    r = api_post(f"{backend_url}/api/ingest", json={"source": doc_src, "content": doc_txt})
                    st.success("✅ Added!")
                except Exception as e:
                    st.error(f"❌ {e}")
    
    st.divider()
    with st.expander("ℹ️ About"):
        st.markdown("""
        **Agentic RAG** features:
        - 🧭 Query routing
        - 📚 FAISS vector retrieval  
        - 🔧 Tool execution
        - 📊 Self-evaluation
        - 💾 Memory
        
        **Stack:** Azure OpenAI + FAISS
        """)

# ─── Main Area ───
st.title("🤖 Agentic RAG Studio")
st.caption("Azure OpenAI (NIQ CIS) • FAISS Vector Search • Intelligent Routing")

tab_chat, tab_data, tab_retrieve, tab_system = st.tabs(["💬 Chat", "📥 Ingest", "🔎 Retrieve", "🧪 System"])

with tab_chat:
    # Display messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "metadata" in msg:
                meta = msg["metadata"]
                
                # Create a nice info box
                info_cols = st.columns([1.5, 1.5, 3])
                with info_cols[0]:
                    st.markdown(get_route_html(meta.get("route", "direct")), unsafe_allow_html=True)
                with info_cols[1]:
                    conf = meta.get("confidence", 0)
                    st.markdown(f'<span class="{get_confidence_class(conf)}">⭐ {conf:.0%}</span>', unsafe_allow_html=True)
                with info_cols[2]:
                    if meta.get("sources"):
                        sources_str = ", ".join(meta['sources'][:2])
                        if len(meta['sources']) > 2:
                            sources_str += f" +{len(meta['sources'])-2} more"
                        st.caption(f"📎 **Sources:** {sources_str}")
                
                if meta.get("reasoning_steps"):
                    with st.expander("🧠 Reasoning Steps", expanded=False):
                        for step in meta["reasoning_steps"]:
                            st.markdown(format_reasoning_step(step), unsafe_allow_html=True)

    # Chat input
    prompt = st.chat_input("Ask your agent...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🤔 Agent is thinking..."):
                try:
                    payload = {"query": prompt, "session_id": st.session_state.session_id}
                    resp = api_post(f"{backend_url}/api/chat", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    answer = data.get("answer", "No answer")
                    st.markdown(answer)

                    # Enhanced metadata display
                    meta_cols = st.columns([1.5, 1.5, 3])
                    with meta_cols[0]:
                        st.markdown(get_route_html(data.get("route", "direct")), unsafe_allow_html=True)
                    with meta_cols[1]:
                        conf = data.get("confidence", 0)
                        st.markdown(f'<span class="{get_confidence_class(conf)}">⭐ {conf:.0%}</span>', unsafe_allow_html=True)
                    with meta_cols[2]:
                        sources = data.get("sources", [])
                        tool_output = data.get("tool_output")
                        if sources:
                            sources_str = ", ".join(sources[:2])
                            if len(sources) > 2:
                                sources_str += f" +{len(sources)-2} more"
                            st.caption(f"📎 **Sources:** {sources_str}")
                        elif tool_output:
                            st.caption(f"🔧 **Tool Result:** {tool_output}")

                    if data.get("reasoning_steps"):
                        with st.expander("🧠 Reasoning Steps", expanded=True):
                            for step in data["reasoning_steps"]:
                                st.markdown(format_reasoning_step(step), unsafe_allow_html=True)

                    st.session_state.last_result = data
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "metadata": {
                            "route": data.get("route"),
                            "confidence": data.get("confidence", 0),
                            "sources": data.get("sources", []),
                            "reasoning_steps": data.get("reasoning_steps", []),
                        }
                    })
                except Exception as e:
                    err = f"❌ Request failed: {e}"
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err, "metadata": {}})
    
    # Quick examples
    st.divider()
    st.subheader("💡 Try These")
    col1, col2, col3, col4 = st.columns(4)
    examples = [("💬 Hello", "Hello! What can you do?"), ("📚 RAG", "What is Agentic RAG?"), ("🔧 Math", "What is sqrt(2048)?"), ("📅 Time", "What time is it?")]
    for col, (label, query) in zip([col1, col2, col3, col4], examples):
        with col:
            if st.button(label, use_container_width=True, key=f"ex_{label}"):
                st.session_state.messages.append({"role": "user", "content": query})
                st.rerun()

with tab_data:
    st.subheader("📥 Ingest Documents")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📚 Sample Docs**")
        if st.button("Load Built-in Samples", type="primary", use_container_width=True):
            try:
                r = api_post(f"{backend_url}/api/ingest-sample")
                st.success(r.json().get("message", "Loaded!"))
            except Exception as e:
                st.error(f"❌ {e}")
    
    with col2:
        st.markdown("**📄 Upload PDFs**")
        uploaded_files = st.file_uploader("Choose PDF files", type=['pdf'], accept_multiple_files=True, key="pdf_upload")
        if uploaded_files and st.button("Upload PDFs", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            total_chunks = 0
            success_count = 0
            
            for idx, uploaded_file in enumerate(uploaded_files):
                try:
                    status_text.text(f"Processing {uploaded_file.name}...")
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    r = api_post(f"{backend_url}/api/ingest-pdf", files=files)
                    r.raise_for_status()
                    
                    # Check if response is JSON
                    try:
                        data = r.json()
                    except:
                        st.error(f"❌ Backend error for {uploaded_file.name}. Response: {r.text[:200]}")
                        continue
                    
                    if "error" in data:
                        st.error(f"❌ {uploaded_file.name}: {data['error']}")
                    else:
                        total_chunks += data.get('chunks_created', 0)
                        success_count += 1
                        st.success(f"✅ {uploaded_file.name}: {data.get('chunks_created', 0)} chunks")
                        
                except Exception as e:
                    st.error(f"❌ Failed to upload {uploaded_file.name}: {str(e)}")
                
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            status_text.empty()
            progress_bar.empty()
            if success_count > 0:
                st.success(f"✅ Uploaded {success_count}/{len(uploaded_files)} PDF(s) successfully!")
                st.info(f"Total chunks created: {total_chunks}")
            else:
                st.error("⚠️ No PDFs were uploaded successfully. Is the Flask backend running?")
    
    with col3:
        st.markdown("**✍️ Custom Text**")
        custom_text = st.text_area("Enter text", height=80, key="ingest_text")
        custom_name = st.text_input("Doc name", "custom-doc", key="ingest_name")
        if st.button("Add Text", use_container_width=True):
            if custom_text:
                try:
                    r = api_post(f"{backend_url}/api/ingest", json={"source": custom_name, "content": custom_text})
                    st.success("✅ Added!")
                except Exception as e:
                    st.error(f"❌ {e}")

with tab_retrieve:
    st.subheader("🔎 Direct Retrieval Test")
    st.caption("Search the FAISS vector store directly to see which chunks would be retrieved for a query")
    
    q = st.text_input("Search query", "What is Agentic RAG?", key="retrieve_q")
    top_k = st.slider("Number of chunks to retrieve", min_value=1, max_value=10, value=3, key="top_k")
    
    if st.button("🔍 Search Documents", type="primary", use_container_width=True):
        try:
            r = api_post(f"{backend_url}/api/search", json={"query": q, "top_k": top_k})
            r.raise_for_status()
            data = r.json()
            
            results = data.get("results", [])
            if results:
                st.success(f"✅ Found {len(results)} relevant chunks")
                
                for i, chunk in enumerate(results, 1):
                    score = chunk.get("score", 0)
                    source = chunk.get("source", "unknown")
                    content = chunk.get("content", "")
                    
                    # Color based on score
                    if score >= 0.7:
                        score_color = "🟢"
                    elif score >= 0.4:
                        score_color = "🟡"
                    else:
                        score_color = "🔴"
                    
                    with st.expander(f"{score_color} Chunk {i}: **{source}** (Score: {score:.2%})", expanded=(i == 1)):
                        st.markdown(f"**Source:** `{source}`")
                        st.markdown(f"**Similarity Score:** {score:.4f}")
                        st.divider()
                        st.markdown("**Content:**")
                        st.text(content)
            else:
                st.warning("⚠️ No documents found. Have you uploaded PDFs or loaded sample documents?")
                
        except Exception as e:
            st.error(f"❌ Search failed: {e}")

with tab_system:
    st.subheader("🧪 System Status")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📊 Full Health Check", use_container_width=True):
            try:
                st.json(api_get(f"{backend_url}/api/health").json())
            except Exception as e:
                st.error(f"❌ {e}")
    
    with col2:
        if st.button("🤖 Test LLM Response", use_container_width=True):
            try:
                r = api_get(f"{backend_url}/api/test-llm")
                st.json(r.json())
            except Exception as e:
                st.error(f"❌ {e}")
    
    st.divider()
    st.markdown("**📝 Last Response Data**")
    st.json(st.session_state.last_result or {"message": "No chat response yet"})

st.divider()
st.caption("Built with ❤️ | Streamlit + Flask + Azure OpenAI + FAISS")
