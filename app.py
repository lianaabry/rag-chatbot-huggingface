import os
import gradio as gr
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from huggingface_hub import InferenceClient
from langchain_core.language_models.llms import LLM
from typing import Optional, List

load_dotenv()

# ── LLM ───────────────────────────────────────────────────
class HFChat(LLM):
    repo_id: str = "Qwen/Qwen2.5-7B-Instruct"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        client = InferenceClient(token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))
        result = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.3,
            model=self.repo_id,
        )
        return result.choices[0].message.content

    @property
    def _llm_type(self) -> str:
        return "hf-chat"

# ── Load vector store ──────────────────────────────────────
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = Chroma(
    persist_directory="chroma_index",
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 8, "fetch_k": 20}
)
# ── Prompt ─────────────────────────────────────────────────
prompt = PromptTemplate.from_template("""You are a helpful assistant. Use the 
context below to answer the question. If the answer is not in the context, 
say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ── Chain ──────────────────────────────────────────────────
llm = HFChat()
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ── Chat function ──────────────────────────────────────────
def chat(question, history):
    if not question.strip():
        return "", history
    answer = chain.invoke(question)
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    return "", history

# ── Gradio UI ──────────────────────────────────────────────
with gr.Blocks(title="RAG Chatbot") as demo:
    gr.Markdown("# 📄 RAG Chatbot\nAsk questions about your document.")

    chatbot = gr.Chatbot(height=400)
    with gr.Row():
        msg = gr.Textbox(
            placeholder="Ask a question about the document...",
            scale=4,
            show_label=False
        )
        send = gr.Button("Send", scale=1, variant="primary")

    gr.Examples(
        examples=[
            "What is this document about?",
            "Summarize the main points.",
            "What are the key findings?",
        ],
        inputs=msg
    )

    send.click(chat, [msg, chatbot], [msg, chatbot])
    msg.submit(chat, [msg, chatbot], [msg, chatbot])

if __name__ == "__main__":
    demo.launch()
