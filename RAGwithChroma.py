import os
import asyncio
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

##############################################################################################################################
#                                        Initialize the Variables and Paths for the PDF                                      #
##############################################################################################################################
file_path = input(r"Enter the path to the PDF file: ")
db_path = "./chroma_db"

##############################################################################################################################
#                                   Extract the Text from the PDF and save into a txt file                                   #
##############################################################################################################################
async def extract_text():
    loader = PyPDFLoader(file_path, extract_images=True)
    pages = loader.load()
    return pages

##############################################################################################################################
#                                Creating the Embeddings & Splitting the Document into Chunks                                #
##############################################################################################################################
async def process_documents():
    pages = await extract_text()
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    text_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
    docs = text_splitter.create_documents([pages])
    return docs, embeddings

##############################################################################################################################
#                                                  Save and load a Chroma Index                                              #
##############################################################################################################################
async def setup_chroma_db(docs, embeddings):
    db = await Chroma.afrom_documents(docs, embeddings, persist_directory=db_path)
    return db

##############################################################################################################################
#                                                         Chat Model                                                         #
##############################################################################################################################
llm = ChatOllama(model="llama3")
prompt = ChatPromptTemplate.from_template("{context}\n\n{topic}")
chain = prompt | llm | StrOutputParser()

##############################################################################################################################
#                       Embedding the Query then Retriving it and Processing it through the ChatModel                        #
##############################################################################################################################
async def query_pdf(db, query, embeddings):
    query_embedding = await embeddings.aembed_query(query)
    retriever = db.as_retriever()
    docs = retriever.invoke(query_embedding)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    async for chunk in chain.astream({"context": context, "topic": query}):
        print(chunk, end="", flush=True)

async def main():
    docs, embeddings = await process_documents()
    new_db = await setup_chroma_db(docs, embeddings)
    
    try:
        while True:
            user_query = input("Enter Your Query (or type 'exit' to quit): ")
            if user_query.lower() == 'exit':
                print("Exiting the chat. Goodbye!")
                break
            await query_pdf(new_db, user_query, embeddings)

    except asyncio.CancelledError:
        print("Process was cancelled. Shutting down gracefully.")
    except Exception as e:
        print(f"An error occurred: {e}")

##############################################################################################################################
#                                                    Run the Main Function                                                   #
##############################################################################################################################
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Process interrupted by user. Exiting.")
