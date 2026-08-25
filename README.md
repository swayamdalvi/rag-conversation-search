# 🔍 Crossword AI — RAG Conversation Search Demo

A **Retrieval-Augmented Generation (RAG)** app that enables semantic search over conversation history. Built as a portfolio project demonstrating the core architecture behind CometChat's Crossword product.

## What it does

Paste any conversation history → ask questions in plain English → get AI-generated answers grounded in what was actually said.

No exact keyword matching. Pure semantic search.

## Architecture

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
 Build context string
      │
      ▼
 Groq LLM (llama-3.3-70b) ──► grounded answer
      │
      ▼
 Answer + source chunks shown to user
```

## Tech stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Embedding model | `all-MiniLM-L6-v2` (sentence-transformers, free, local) |
| Vector database | ChromaDB (in-memory) |
| Document chunking | LangChain `RecursiveCharacterTextSplitter` |
| LLM | Groq `llama-3.3-70b-versatile` |

## Setup

```bash
# 1. Clone
git clone https://github.com/yourusername/rag-conversation-search
cd rag-conversation-search

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Groq API key (free at console.groq.com)
export GROQ_API_KEY=your_key_here

# 4. Run
streamlit run app.py
```

## How RAG works (the simple version)

**Indexing (once):**
1. Split conversation text into 300-char chunks with 50-char overlap
2. Embed each chunk into a 384-dimensional vector
3. Store vectors + text in ChromaDB

**Querying (every request):**
1. Embed the user's question into the same vector space
2. Find the 5 most similar chunks (cosine similarity)
3. Pass chunks as context to the LLM
4. LLM answers using ONLY the retrieved context

This prevents hallucination — the model can only reference what was actually said.

## Connection to production AI systems

This demo mirrors the architecture of:
- **CometChat Crossword** — RAG over conversation history for commerce AI
- **SNAIA (my Snatcho internship project)** — `fetch_product_context()` = retrieval, `call_groq(search_context=products)` = RAG generation

## Advanced improvements (mention in interviews)

- **Hybrid search**: Vector search + BM25 keyword search combined for better recall
- **Reranking**: Cross-encoder to re-score retrieved chunks before sending to LLM
- **Persistent storage**: Replace in-memory ChromaDB with Pinecone for production
- **Metadata filtering**: Filter by date, speaker, or channel before semantic search
- **Query expansion**: Ask LLM to rephrase query multiple ways, search all, merge results

## Author

Swayam Dalvi — AI R&D Intern, Snatcho India (May–Aug 2026)