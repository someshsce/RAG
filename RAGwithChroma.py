import asyncio
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from uuid import uuid4
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


async def extract_text(file_path):
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    return pages

async def process_documents(file_path):
    pages = await extract_text(file_path)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    text_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
    pages = [page for page in pages if page.page_content.strip()]
    if not pages:
        raise ValueError("No readable text found. Use a text PDF or run OCR first.")
    docs = text_splitter.split_documents(pages)
    return docs, embeddings

async def setup_chroma_db(docs, embeddings):
    db = await Chroma.afrom_documents(docs, embeddings, collection_name="pdf_" + uuid4().hex)
    return db

llm = ChatOllama(model="llama3")
prompt = ChatPromptTemplate.from_template("{context}\n\n{topic}")
chain = prompt | llm | StrOutputParser()

async def query_pdf(db, query):
    retriever = db.as_retriever()
    docs = await retriever.ainvoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    async for chunk in chain.astream({"context": context, "topic": query}):
        print(chunk, end="", flush=True)
    print()

async def main():
    file_path = input("Enter the path to the PDF file: ").strip()
    docs, embeddings = await process_documents(file_path)
    new_db = await setup_chroma_db(docs, embeddings)
    
    try:
        while True:
            user_query = input("Enter Your Query (or type 'exit' to quit): ")
            if user_query.lower() == 'exit':
                print("Exiting the chat. Goodbye!")
                break
            await query_pdf(new_db, user_query)

    except asyncio.CancelledError:
        print("Process was cancelled. Shutting down gracefully.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Process interrupted by user. Exiting.")
