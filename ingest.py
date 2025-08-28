# ingest.py
import os
import pymongo
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from typing import List, Dict

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
mongo_client = pymongo.MongoClient(MONGO_URI)
collection = mongo_client["support_agent"]["knowledge_base"]

# Load Hugging Face embedding model (384-dim)
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def load_pdf(file_path: str) -> str:
    """Extract text from all pages of a PDF."""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content + "\n"
    return text.strip()

def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> List[str]:
    """Split text into overlapping chunks (by words)."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:  # avoid empty chunks
            chunks.append(chunk)
    return chunks

def embed_and_store(chunks: List[str]) -> None:
    """Embed chunks and insert them into MongoDB."""
    if not chunks:
        print("⚠️ No chunks to insert.")
        return

    embeddings = embedding_model.encode(chunks, show_progress_bar=True).tolist()

    docs: List[Dict] = []
    for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        docs.append({
            "chunk_id": idx,
            "text": chunk,
            "embedding": embedding
        })

    if docs:
        collection.insert_many(docs)
        print(f"✅ Inserted {len(docs)} chunks into Atlas.")

if __name__ == "__main__":
    file_path = "faq.pdf"  # replace with your actual file
    text = load_pdf(file_path)
    if not text:
        print("⚠️ No text extracted from PDF.")
    else:
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        print(f"📑 Split into {len(chunks)} chunks.")
        embed_and_store(chunks)
