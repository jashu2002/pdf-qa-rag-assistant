# PDF Q&A Assistant (RAG)

> 🚀 **Live Demo:** [https://jashu2002.github.io/pdf-qa-rag-assistant/](https://jashu2002.github.io/pdf-qa-rag-assistant/)

Upload any PDF and ask questions about it in a chat. The app finds the most relevant parts of the document and uses Google Gemini to answer **only from those parts**, with page numbers.

This is a **Retrieval-Augmented Generation (RAG)** project.

## How it works

```
PDF -> extract text -> split into chunks -> embeddings -> FAISS index
                                                              |
Question -> embedding -> find top 4 similar chunks -----------+
                                    |
                   Gemini LLM answers using only those chunks
```

1. **Extract** text from each page with `pypdf`.
2. **Chunk** the text into 800-character pieces with 150-character overlap, so ideas aren't cut in half.
3. **Embed** each chunk with `all-MiniLM-L6-v2` (Sentence Transformers). An embedding is a list of numbers that captures meaning, so similar text has similar vectors.
4. **Index** the vectors in **FAISS** for fast similarity search (cosine similarity).
5. **Retrieve** the 4 chunks closest to the question.
6. **Generate** an answer with Gemini, using a prompt that tells it to answer only from the retrieved context. This reduces hallucinations.

## Tech stack

Python, Sentence Transformers, FAISS, Google Gemini API, Streamlit, pypdf

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### API Key Options (BYOK Architecture)

- **Bring Your Own Key (Web UI)**: Enter your key directly into the sidebar in the web app. Keys are held strictly in memory for that user's session and never saved to disk.
- **Environment Variable (.env)**: Copy `.env.example` to `.env` and configure `GEMINI_API_KEY`.
- **Free / Keyless Mode**: Without an API key, the app still performs semantic vector search and displays the most relevant passages with similarity scores.

## Deploying to Cloud (e.g. Streamlit Cloud)

Because the app supports **Bring Your Own Key**, you can deploy the repository publicly to **Streamlit Community Cloud** or **Hugging Face Spaces** without adding any server-side API secrets. Visitors simply provide their own free Gemini key in the sidebar, protecting you from unexpected quota consumption or security risks.

## Project structure

```
rag.py      # RAG pipeline: extract, chunk, embed, index, search, answer
app.py      # Streamlit chat UI
```

## Possible improvements

- Support multiple PDFs at once
- Save the FAISS index to disk so documents don't need re-indexing
- Add OCR for scanned PDFs
- Evaluate answer quality on a set of test questions
