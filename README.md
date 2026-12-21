# PDF retrieval experiments
**Python · LangChain · Ollama · FAISS · Chroma**

How does the choice of vector store affect the evidence supplied to a language model? These two command-line prototypes use a common document pipeline so you can inspect the retrieved passages for the same question.

| Implementation | Index behaviour |
| --- | --- |
| [FAISS](RAGwithFAISS.py) | Builds an in-memory index for this run without reloading a serialized file. |
| [Chroma](RAGwithChroma.py) | Creates a uniquely named in-memory collection for each run. |

## Pipeline

PyPDFLoader reads the document. SemanticChunker splits the text, `nomic-embed-text` embeds it, and the script combines retrieved passages into a prompt for `llama3`.

## Reproducing the experiment

Use a text-based sample PDF, a running Ollama service and an isolated Python environment. Dependencies include PyPDF, LangChain Core, Community and Experimental, FAISS CPU, langchain-chroma and ChromaDB. The imports use older LangChain interfaces and versions are unpinned.

```bash
ollama pull nomic-embed-text
ollama pull llama3
python RAGwithFAISS.py
python RAGwithChroma.py
```

Enter a PDF path at the prompt. Use `exit` to end each session.

Both CLIs pass the question as text to the asynchronous retriever. The splitter preserves page metadata and rejects documents without readable text.

Run `python -m unittest -v test_retrieval` for offline checks of document handling, query type and index isolation. These tests use mocks. A real PDF, vector backend and Ollama are still required for an integration test.

## Evaluation checklist

1. Choose a fact on a known page, a paraphrase and a question the PDF cannot answer.
2. Inspect the returned documents before the script joins their text. Record the source page and relevant passage for each query.
3. Compare evidence coverage and unsupported statements separately. A fluent answer alone tells you little about retrieval quality.

[main1.py](main1.py) contains a separate FastAPI prototype for sessions, uploads and questions. Unlike the CLI examples, this prototype still saves and reloads a serialized FAISS index and shares state across requests. Do not expose it as a service or load untrusted files. Use the CLI for the demonstration. No benchmark or production deployment is claimed.
