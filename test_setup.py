import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
print("Token loaded:", token[:10] + "..." if token else "NOT FOUND")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
test = model.encode(["Hello world"])
print("Embedding shape:", test.shape)
print("✅ Setup complete!")