import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

# ── Config ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your_groq_key_here")
MODEL = "openai/gpt-oss-20b"
EMBED_MODEL = "all-MiniLM-L6-v2"   # free, runs locally, no API key needed
COLLECTION = "crossword_conversations"

# ── Init clients (cached so they load once) ──────────────────────────────────
@st.cache_resource
def load_clients():
    groq_client = Groq(api_key=GROQ_API_KEY)
    embed_model = SentenceTransformer(EMBED_MODEL)
    chroma_client = chromadb.Client()
    return groq_client, embed_model, chroma_client

groq_client, embed_model, chroma = load_clients()

# ── Core functions ────────────────────────────────────────────────────────────

def embed(text: str) -> list:
    """Convert text to embedding vector."""
    return embed_model.encode(text).tolist()

def index_text(raw_text: str) -> int:
    """Chunk raw text and store in ChromaDB. Returns number of chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", " "]
    )
    chunks = splitter.split_text(raw_text)

    # Reset collection on each new index
    try:
        chroma.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = chroma.create_collection(COLLECTION)

    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk],
            embeddings=[embed(chunk)],
            ids=[f"chunk_{i}"]
        )

    st.session_state.collection = collection
    return len(chunks)

def retrieve(question: str, top_k: int = 5) -> list[str]:
    """Semantic search — returns top_k relevant chunks."""
    collection = st.session_state.collection
    results = collection.query(
        query_embeddings=[embed(question)],
        n_results=top_k
    )
    return results["documents"][0]   # list of strings

def generate(question: str, chunks: list[str]) -> str:
    """RAG generation — answer grounded in retrieved chunks only."""
    context = "\n\n---\n\n".join(chunks)

    system_prompt = """You are Crossword AI, a conversation intelligence assistant.
Answer the user's question using ONLY the conversation excerpts provided as context.
If the answer is not found in the context, say: "I could not find this in your conversations."
Be concise. Cite which part of the conversation your answer comes from."""

    user_prompt = f"""Context (retrieved conversation excerpts):
{context}

Question: {question}"""

    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt}
        ],
        temperature=0.2,
        max_tokens=512
    )
    return response.choices[0].message.content

# ── Streamlit UI ─────────────────────────────────────────────────────────────

st.set_page_config(page_title="Crossword AI", page_icon="🔍", layout="wide")

st.title("🔍 Crossword AI — Conversation Search")
st.caption("RAG demo: semantic search over conversation history using ChromaDB + Groq")

col1, col2 = st.columns([1, 1], gap="large")

# LEFT: Index
with col1:
    st.subheader("📁 Step 1 — Index conversations")
    st.caption("Paste any conversation history, meeting notes, or chat exports.")

    sample = """Alice: Hey, did you get a chance to review the Q3 revenue numbers?
Bob: Yes! Q3 was 2.4 million, up 18% from last quarter. Really strong growth.
Alice: That's great. What drove it?
Bob: Mainly the new enterprise clients — Acme Corp and TechStart both closed in August.

Alice: What about the checkout bug? Is it fixed?
Bob: Priya's team pushed the fix on Friday. It's live in production now.
Alice: Good. We need zero bugs before the launch next week.

Team meeting notes (Aug 15):
- AI features are the top priority for 2026 roadmap
- Need to hire 2 more ML engineers by Q1
- Budget approved for GPU infrastructure upgrade
- Launch date confirmed: September 1st"""

    raw_text = st.text_area(
        "Conversation history:",
        value=sample,
        height=280,
        placeholder="Paste your conversations here..."
    )

    if st.button("⚡ Index conversations", type="primary", use_container_width=True):
        if raw_text.strip():
            with st.spinner("Chunking and embedding..."):
                n_chunks = index_text(raw_text)
            st.success(f"Indexed {n_chunks} chunks. Ready to search!")
            st.session_state.indexed = True
        else:
            st.error("Paste some conversation text first.")

    # Show what's happening under the hood
    with st.expander("🔧 What happens when you click Index?"):
        st.markdown("""
1. **Chunking**: Text split into 300-char chunks with 50-char overlap (LangChain `RecursiveCharacterTextSplitter`)
2. **Embedding**: Each chunk → vector (384 dimensions) via `all-MiniLM-L6-v2` (runs locally, free)
3. **Storage**: Vectors + text stored in ChromaDB in-memory collection
        """)

# RIGHT: Query
with col2:
    st.subheader("💬 Step 2 — Ask questions")
    st.caption("Search your conversations semantically — no need for exact keywords.")

    if "indexed" not in st.session_state:
        st.info("Index your conversations on the left first.")
    else:
        # Example questions
        examples = [
            "What was the Q3 revenue?",
            "Who are the new enterprise clients?",
            "Is the checkout bug fixed?",
            "What are the AI plans for 2026?",
            "When is the launch date?",
        ]
        st.caption("Try an example:")
        cols = st.columns(2)
        for i, ex in enumerate(examples):
            if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state.question = ex

        question = st.text_input(
            "Your question:",
            value=st.session_state.get("question", ""),
            placeholder="What did we discuss about the product roadmap?",
            key="q_input"
        )

        top_k = st.slider("Chunks to retrieve", min_value=1, max_value=10, value=5)

        if st.button("🔍 Search", type="primary", use_container_width=True):
            if question.strip():
                with st.spinner("Retrieving relevant chunks..."):
                    chunks = retrieve(question, top_k=top_k)

                with st.spinner("Generating answer with Groq..."):
                    answer = generate(question, chunks)

                st.markdown("### Answer")
                st.success(answer)

                with st.expander(f"📄 Retrieved chunks ({len(chunks)})"):
                    for i, chunk in enumerate(chunks, 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.info(chunk)

                with st.expander("🔧 What happened?"):
                    st.markdown(f"""
1. **Query embedded**: "{question}" → 384-dim vector
2. **Semantic search**: ChromaDB found {len(chunks)} most similar chunks (cosine similarity)
3. **Context built**: Chunks joined and passed to Groq LLM
4. **RAG generation**: `{MODEL}` answered using ONLY retrieved context
                    """)
            else:
                st.error("Enter a question first.")

# ── Architecture diagram ──────────────────────────────────────────────────────
st.divider()
st.subheader("📐 Architecture")
st.markdown("""
```
User question
      │
      ▼
 Embed question ──► all-MiniLM-L6-v2 ──► 384-dim vector
      │
      ▼
 ChromaDB semantic search ──► top-5 similar chunks
      │
      ▼
 Build context string (chunks joined)
      │
      ▼
 Groq LLM (llama-3.3-70b) ──► grounded answer
      │
      ▼
 User sees answer + source chunks
```

**This is RAG.** The same pattern powers CometChat's Crossword product — 
retrieval over conversation history + LLM generation grounded in what was retrieved.
""")

st.divider()
st.caption("Built with: Streamlit · ChromaDB · sentence-transformers · LangChain · Groq  |  Your CometChat portfolio project")
