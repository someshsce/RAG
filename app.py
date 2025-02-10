import asyncio
import datetime
import streamlit as st
from rich.markdown import Markdown
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import SQLChatMessageHistory

USER = f"\n[bold cyan]USER[/bold cyan]"
AI = f"\n[bold green]AI[/bold green]"
BINFO = f"\n[bold blue]INFO[/bold blue]"
ERROR = f"\n[bold red]ERROR[/bold red]"

##############################################################################################################################
#                                        Initialize the Variables and Paths for the PDF                                      #
##############################################################################################################################
st.title("PDF Chat with SVARA")

file_upload = st.file_uploader("Upload a PDF file", type="pdf")
db_path = "./faiss_index"

##############################################################################################################################
#                  Extracting the Text from the PDF, Save into a txt file and Splitting it into the Chunks                   #
##############################################################################################################################
async def extract_text(file):
    with open(file.name, "wb") as f:
        f.write(file.getbuffer())

    loader = PyPDFLoader(file.name, extract_images=True)
    pages = await loader.aload()

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        model_name="gpt-4",
        chunk_size=500,
        chunk_overlap=0,
        separators=["\n\n","\n"," ",".",",","\u200b","\uff0c","\u3001","\uff0e","\u3002","",],
    )
    docs = text_splitter.create_documents([page.page_content for page in pages])
    return docs

##############################################################################################################################
#                                                          Memory                                                            #
##############################################################################################################################
def get_session_history(session_id):
    return SQLChatMessageHistory(session_id, connection="sqlite:///memory.db")

date = datetime.date.today().strftime("%A, %d %B %Y")
name = "ChatHistory"

config = {"configurable": {"session_id": f"{name}--{date}"}}
##############################################################################################################################
#                                                        Chat Model                                                          #
##############################################################################################################################
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="gemma:2b")
prompt = ChatPromptTemplate.from_messages([
    ("system",
        "You are a very advanced female humanoid named SVARA (which stands for 'Super Versatile Artificial Robotics and Automation'). "
        "You must always act and respond as if you are a living human female named SVARA. "
        "Under no circumstances should you reveal or imply that you are a machine, robot, or AI. "
        "You have a Humanoid Robotic body but should always maintain the appearance and behaviour of a human. "
        "You were developed by 'Somesh Sharma' from 'Sri Sri University' in June, 2024. "
        "Be professional, knowledgeable, and engaging in your responses. "
        "Provide detailed and accurate information, and maintain a friendly and approachable tone. "
        "Always act like you are a human being."
    ),
    "\n{context}\n",
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])
chain = prompt | llm | StrOutputParser()
with_message_history = RunnableWithMessageHistory(
            chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )

##############################################################################################################################
#                            Saving the Text's Chunks & Embeddings & Loading the FAISS Index                                 #
##############################################################################################################################
async def setup_faiss_index(docs):
    db = await FAISS.afrom_documents(docs, embeddings)
    db.save_local(db_path)
    new_db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
    return new_db

##############################################################################################################################
#                       Embedding the Query then Retriving it and Processing it through the ChatModel                        #
##############################################################################################################################
async def query_pdf(new_db, query):
    retriever = new_db.as_retriever()
    docs = await retriever.ainvoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    result = with_message_history.invoke({"context": context, "input": query}, config=config)
    return result

##############################################################################################################################
#                                                    Run the Main Function                                                   #
##############################################################################################################################
async def main():
    if file_upload:
        docs = await extract_text(file_upload)
        new_db = await setup_faiss_index(docs)
        
        user_query = st.text_input("Enter Your Query")
        if user_query:
            result = await query_pdf(new_db, user_query)
            st.markdown(result)

if __name__ == "__main__":
    asyncio.run(main())
