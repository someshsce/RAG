# Asking questions about a PDF
**Python · LangChain · Ollama · FAISS · Chroma**

Two command-line experiments use the same local models to answer questions about a PDF. The useful comparison is which passages each index brings back for the same question.

## Follow a question

1. Load a text-based PDF using PyPDFLoader and split the text with SemanticChunker.
2. Embed the chunks with `nomic-embed-text` and store them in [FAISS](RAGwithFAISS.py) or [Chroma](RAGwithChroma.py).
3. Retrieve passages and pass context to `llama3` through Ollama.

## Local experiment

Use a fresh Python environment with LangChain, its community and experimental packages, PyPDF, FAISS CPU and ChromaDB. These scripts use older LangChain import paths. Dependency versions are unpinned. Start Ollama before running either script.

```bash
ollama pull nomic-embed-text
ollama pull llama3
python RAGwithFAISS.py
# Repeat with the same file and questions
python RAGwithChroma.py
```

Enter the PDF path when prompted. Type `exit` to finish a session. Use a public sample document and try a direct fact, a paraphrase and a question the document cannot answer. Record the source page and whether the answer is supported. No performance ranking is assumed.

[main1.py](main1.py) is a separate FastAPI experiment with session, upload and question endpoints. Keep it local while evaluating it.
