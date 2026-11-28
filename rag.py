"""Core RAG (Retrieval-Augmented Generation) pipeline.

Steps:
1. Extract text from a PDF
2. Split the text into overlapping chunks
3. Turn each chunk into an embedding (a vector of numbers that captures meaning)
4. Store the vectors in a FAISS index for fast similarity search
5. For a question: embed it, find the most similar chunks, and ask an LLM
   to answer using only those chunks
"""
import os

from dotenv import load_dotenv
import faiss
import numpy as np
from pypdf import PdfReader

load_dotenv()

EMBED_MODEL = "all-MiniLM-L6-v2"   # small, fast, runs on CPU
CANDIDATE_MODELS = [
    os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]

_embedder = None


def get_embedder():
    """Load the sentence-transformer model once and reuse it."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def embed(texts: list[str]) -> np.ndarray:
    vectors = get_embedder().encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype="float32")


def extract_text(pdf_file) -> list[tuple[int, str]]:
    """Return a list of (page_number, page_text)."""
    reader = PdfReader(pdf_file)
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def chunk_pages(pages, chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    """Split page text into overlapping chunks so context isn't cut mid-idea."""
    chunks = []
    for page_no, text in pages:
        text = " ".join(text.split())
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_size]
            if piece.strip():
                chunks.append({"page": page_no, "text": piece})
            start += chunk_size - overlap
    return chunks


class DocumentIndex:
    """Holds the chunks and their FAISS vector index."""

    def __init__(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("No text found in the PDF (it may be a scanned image).")
        self.chunks = chunks
        vectors = embed([c["text"] for c in chunks])
        # Inner product on normalized vectors = cosine similarity
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, question: str, k: int = 4) -> list[dict]:
        q = embed([question])
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [
            {**self.chunks[i], "score": round(float(s), 3)}
            for s, i in zip(scores[0], ids[0]) if i != -1
        ]


def build_prompt(question: str, context: list[dict]) -> str:
    sources = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in context)
    return (
        "You are a helpful assistant that answers questions about a document.\n"
        "Use ONLY the context below. If the answer is not in the context, say "
        "\"I couldn't find that in the document.\" Mention page numbers you used.\n\n"
        f"Context:\n{sources}\n\nQuestion: {question}\nAnswer:"
    )


def answer(question: str, context: list[dict], api_key: str | None = None) -> str:
    """Ask Gemini to answer from the retrieved context."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key or key in ("your_key_here", "your_api_key_here", "your_key"):
        return (
            "⚠️ **No valid GEMINI_API_KEY configured.**\n\n"
            "You can enter your API key in the sidebar on the left, or add it to the `.env` file.\n"
            "In the meantime, the most relevant passages retrieved from your document are shown in **Sources used** below."
        )
    from google import genai
    client = genai.Client(api_key=key)
    prompt = build_prompt(question, context)
    last_error = None

    for model in CANDIDATE_MODELS:
        try:
            response = client.models.generate_content(
                model=model, contents=prompt
            )
            return response.text
        except Exception as e:
            last_error = e
            continue

    return (
        f"⚠️ **Gemini API Error:** {last_error}\n\n"
        "Please check that your API key is valid (get one from https://aistudio.google.com/apikey). "
        "You can also check the relevant document excerpts in **Sources used** below."
    )
