# RAG Chatbot

A Retrieval-Augmented Generation chatbot that answers questions 
about academic papers using local embeddings and open-source LLMs.

## Tech stack
- LangChain — RAG pipeline
- ChromaDB — vector store
- HuggingFace — embeddings + LLM (Qwen2.5-7B)
- Gradio — chat UI

## How it works
1. PDF is chunked and embedded using sentence-transformers
2. Chunks are stored in ChromaDB vector store
3. User question is embedded and matched to relevant chunks
4. Qwen2.5-7B generates an answer grounded in retrieved context

## Skills demonstrated
- RAG pipeline architecture
- Vector similarity search
- Prompt engineering
- Open-source LLM integration
- Python, LangChain, HuggingFace ecosystem