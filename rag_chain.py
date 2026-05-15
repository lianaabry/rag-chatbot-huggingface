import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from huggingface_hub import InferenceClient
from langchain_core.language_models.llms import LLM
from typing import Optional, List

load_dotenv()

# ── 1. Load vector store ───────────────────────────────────
print("📂 Loading vector store...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = Chroma(
    persist_directory="chroma_index",
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ── 2. Set up LLM ─────────────────────────────────────────
print("🤖 Loading LLM...")
class HFChat(LLM):
    repo_id: str = "Qwen/Qwen2.5-7B-Instruct"  # ← update this line

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        client = InferenceClient(
            model=self.repo_id,
            token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
        )
        result = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.3,
        )
        return result.choices[0].message.content

    @property
    def _llm_type(self) -> str:
        return "hf-chat"

llm = HFChat()

# ── 3. Prompt ──────────────────────────────────────────────
prompt = PromptTemplate.from_template("""You are a helpful assistant. Use the 
context below to answer the question. If the answer is not in the context, 
say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:""")

# ── 4. Helper to format retrieved chunks ──────────────────
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ── 5. Build chain ─────────────────────────────────────────
print("⛓️  Building RAG chain...")
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ── 6. Test ────────────────────────────────────────────────
print("✅ Chain ready! Testing...\n")
question = "What is this document about?"
answer = chain.invoke(question)

print(f"Question: {question}")
print(f"\nAnswer: {answer}")