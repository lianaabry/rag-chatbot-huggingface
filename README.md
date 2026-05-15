# 📄 RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions
about PDF documents using open-source LLMs and local vector search.

## 🛠 Tech Stack
- **LangChain** — RAG pipeline orchestration
- **ChromaDB** — local vector store
- **HuggingFace** — embeddings (all-MiniLM-L6-v2) + LLM (Qwen2.5-7B)
- **Gradio** — chat UI
- **Python 3.11**

## 🏗 Architecture
PDF → Chunker → Embedder → ChromaDB
↓
User Question → Embedder → Retriever → LLM → Answer

## 🚀 Run Locally

1. Clone the repo
```bash
   git clone https://github.com/YOUR_USERNAME/rag-chatbot.git
   cd rag-chatbot
```

2. Install dependencies
```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
```

3. Add your HuggingFace token to `.env`
HUGGINGFACEHUB_API_TOKEN=hf_your_token_here

4. Add your PDF and index it
```bash
   cp your_document.pdf document.pdf
   python ingest.py
```

5. Run the app
```bash
   python app.py
```

## 💡 How It Works
1. PDF is split into 1000-character chunks with 150-char overlap
2. Each chunk is embedded using `sentence-transformers/all-MiniLM-L6-v2`
3. Embeddings are stored locally in ChromaDB
4. User question is embedded and matched to top-8 most relevant chunks
5. Qwen2.5-7B generates an answer grounded strictly in retrieved context
6. If the answer is not in the document, the model says so — no hallucination

## ⚠️ Known Limitations
- Cannot answer questions about document metadata (page count, file size)
- Answer quality depends on chunk retrieval — works best with specific questions
- Free HuggingFace Inference API has rate limits
