# PDF Q&A with LangChain, FAISS, and Groq

Ask questions about a PDF in your terminal and see which pages the chatbot retrieved. The included [six-page guide](documents/python.pdf) explains the chatbot itself, so you can try it by asking **“How does the chatbot calculate source page numbers?”**

The project uses retrieval-augmented generation (RAG). It searches the PDF locally, then sends your question and the matching passages to Groq to generate an answer.

> **Privacy** — Use a PDF whose contents you can share with Groq. Keep your API key in the local `.env` file, which Git ignores.

## Quick start on Windows

Use PowerShell with Python 3.12 and a Groq API key that can access `openai/gpt-oss-20b`. Run the commands from the folder containing [main.py](main.py).

### 1. Set up Python

For a fresh checkout, create a virtual environment and install the [dependencies](requirements.txt). If you already have the project environment at `venv\py312`, skip to step 2.

```powershell
py -3.12 -m venv venv\py312
.\venv\py312\Scripts\python.exe -m pip install -r requirements.txt
```

These commands use the environment's Python directly. Activation is optional.

### 2. Configure Groq

Create a file named `.env` next to `main.py` if it doesn't exist. Replace the placeholder below with your key. If the key is already configured, leave it in place.

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Start the chatbot

```powershell
.\venv\py312\Scripts\python.exe main.py
```

The first run downloads the embedding model from Hugging Face. Once you see `You:`, enter a question. Type `exit` to quit. Each question is independent, so include the relevant details even in follow-ups.

## Try the sample PDF

| Question | What to look for |
| --- | --- |
| Where does the chatbot get its information? | Page 1 describes how the PDF is loaded. |
| What chunk size and overlap does this project use? | Page 2 gives a 500-character limit and a 50-character target overlap. |
| Why can three matches produce only two source pages? | Pages 4 and 6 explain repeated page numbers. |
| What is the capital of France? | The guide doesn't cover this. The prompt asks the model to reply “I don't know based on the provided document.” |

**Reading the results** — `Source Pages` lists the unique PDF page numbers of all retrieved passages, starting at 1. For example, matches from pages 4, 2, and 4 display as `[2, 4]`. Check those pages to verify the answer. A retrieved passage can be irrelevant, and the model may still make mistakes.

## How it works

1. **Load and split.** `PyPDFLoader` extracts text page by page. `RecursiveCharacterTextSplitter` divides it into overlapping chunks while retaining page metadata.
2. **Index locally.** `sentence-transformers/all-MiniLM-L6-v2` converts the chunks to vectors. FAISS stores them in memory and rebuilds the index each time the program starts.
3. **Retrieve.** The same embedding model converts the question to a vector. FAISS finds up to three similar chunks (`k=3`).
4. **Answer.** LangChain combines the retrieved text and question into one prompt. `ChatGroq` calls `openai/gpt-oss-20b` at temperature 0. The program prints the answer and sorted source pages.

## Use another PDF

Keep a copy of the sample if you want to reuse it. Put your own text-based PDF at `documents/python.pdf` and restart the chatbot to rebuild the index. Image-only scans need optical character recognition (OCR) first.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `No module named 'dotenv'` | Run the install command in step 1. Use the same Python executable in step 3. |
| `No matching distribution found for langchain-classic` | Check the interpreter with `.\venv\py312\Scripts\python.exe --version`. Use Python 3.12 for this setup. |
| `Groq API key not found` | Check that `.env` contains a nonempty `GROQ_API_KEY` and is saved next to `main.py`. |
| Groq returns `404 model_not_found` | Check which chat models your Groq account can access. If needed, update the `model` value in `ChatGroq` and restart. |
| PDF missing or unreadable | Run from the project root and confirm that `documents/python.pdf` opens and contains selectable text. |
