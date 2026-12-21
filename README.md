# PDF retrieval experiments
**Python · LangChain · Ollama · FAISS · Chroma**

How does the choice of vector store affect the evidence supplied to a language model? These two command-line prototypes use a common document pipeline so you can inspect the retrieved passages for the same question.

| Implementation | Index behaviour |
| --- | --- |
| [FAISS](RAGwithFAISS.py) | Saves an index locally and loads it again before retrieval. Only load an index you created and trust. The script enables unsafe deserialization. |
| [Chroma](RAGwithChroma.py) | Writes to a persistent local collection. Use a fresh working directory for each comparison to avoid mixing runs. |

## Pipeline

PyPDFLoader reads the document. SemanticChunker splits the text, `nomic-embed-text` embeds it, and the script combines retrieved passages into a prompt for `llama3`.

## Reproducing the experiment

Use a text-based sample PDF, a running Ollama service and an isolated Python environment. Dependencies include PyPDF, LangChain Core, Community and Experimental, FAISS CPU and ChromaDB. The imports use older LangChain interfaces and versions are unpinned.

```bash
ollama pull nomic-embed-text
ollama pull llama3
python RAGwithFAISS.py
python RAGwithChroma.py
```

Enter a PDF path at the prompt. Use `exit` to end each session.

**Compatibility caveat.** Both scripts pass a precomputed embedding into `retriever.invoke`. LangChain text retrievers generally expect a query string. If retrieval fails, check the installed interface and use the original question for text retrieval or a compatible vector-search method for embeddings. Resolve this before comparing results.

## Evaluation checklist

1. Choose a fact on a known page, a paraphrase and a question the PDF cannot answer.
2. Inspect the returned documents before the script joins their text. Record the source page and relevant passage for each query.
3. Compare evidence coverage and unsupported statements separately. A fluent answer alone tells you little about retrieval quality.

[main1.py](main1.py) contains a separate FastAPI prototype for sessions, uploads and questions. Evaluate it locally with synthetic data. No benchmark or production deployment is claimed.
