import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# ── 1. Load PDF ────────────────────────────────────────────
print("📄 Loading PDF...")
loader = PyPDFLoader("document.pdf")
pages = loader.load()
print(f"   Loaded {len(pages)} pages")

# ── 2. Split into chunks ───────────────────────────────────
print("✂️  Chunking text...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,       # characters per chunk
    chunk_overlap=150,     # overlap so context isn't lost at boundaries
)
chunks = splitter.split_documents(pages)
print(f"   Created {len(chunks)} chunks")

# ── 3. Create embeddings ───────────────────────────────────
print("🔢 Creating embeddings (first run downloads the model ~90MB)...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ── 4. Store in FAISS vector store ────────────────────────
print("💾 Building vector store...")
vectorstore = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="chroma_index"
)
print("✅ Done! Vector store saved to chroma_index/")
