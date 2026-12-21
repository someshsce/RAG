"""Offline contract tests. Run with python -m unittest -v test_retrieval."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4


def functions(filename):
    # Isolate these async functions without loading models or external services.
    tree = ast.parse(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)]
    scope = {"uuid4": uuid4}
    exec(compile(tree, filename, "exec"), scope)
    return scope


class RetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_retrieval(self):
        for filename in ("RAGwithFAISS.py", "RAGwithChroma.py"):
            with self.subTest(filename=filename):
                scope = functions(filename)
                db = Mock()
                retrieve = AsyncMock(return_value=[SimpleNamespace(page_content="Bihar")])
                db.as_retriever.return_value.ainvoke = retrieve

                async def stream(payload):
                    self.assertEqual(payload, {"context": "Bihar", "topic": "Where?"})
                    yield ""

                scope["chain"] = SimpleNamespace(astream=stream)
                await scope["query_pdf"](db, "Where?")
                retrieve.assert_awaited_once_with("Where?")

    async def test_pages_and_empty_input(self):
        for filename in ("RAGwithFAISS.py", "RAGwithChroma.py"):
            scope = functions(filename)
            page = SimpleNamespace(page_content="Hello", metadata={"page": 1})
            scope.update(OllamaEmbeddings=Mock(), SemanticChunker=Mock(),
                         extract_text=AsyncMock(return_value=[page]))
            await scope["process_documents"]("example.pdf")
            scope["SemanticChunker"].return_value.split_documents.assert_called_once_with([page])
            scope["extract_text"].return_value = [SimpleNamespace(page_content=" ")]
            with self.assertRaises(ValueError):
                await scope["process_documents"]("blank.pdf")

    async def test_index_isolation(self):
        scope = functions("RAGwithChroma.py")
        build = AsyncMock()
        scope["Chroma"] = SimpleNamespace(afrom_documents=build)
        for _ in range(2):
            await scope["setup_chroma_db"]([], None)
        names = {call.kwargs["collection_name"] for call in build.await_args_list}
        self.assertEqual(len(names), 2)
        scope = functions("RAGwithFAISS.py")
        scope["FAISS"] = SimpleNamespace(afrom_documents=AsyncMock(return_value="index"))
        self.assertEqual(await scope["setup_faiss_index"]([], None), "index")
