import asyncio
import datetime
from rich import print
from rich.console import Console
from rich.progress import Progress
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

console = Console()

USER = f"\n[bold cyan]USER[/bold cyan]"
AI = f"\n[bold green]AI[/bold green]"
BINFO = f"\n[bold blue]INFO[/bold blue]"
ERROR = f"\n[bold red]ERROR[/bold red]"

##############################################################################################################################
#                                        Initialize the Variables and Paths for the PDF                                      #
##############################################################################################################################
file_path = console.input(f"{AI} Enter the path to the PDF file: ")
db_path = "./faiss_index"

##############################################################################################################################
#                  Extracting the Text from the PDF, Save into a txt file and Splitting it into the Chunks                   #
##############################################################################################################################
async def extract_text(progress):
    loader = PyPDFLoader(file_path, extract_images=True)
    pages = await loader.aload()
    
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        model_name="gpt-4",
        chunk_size=500,
        chunk_overlap=0,
        separators=["\n\n","\n"," ",".",",","\u200b","\uff0c","\u3001","\uff0e","\u3002","",],
    )
    docs = text_splitter.create_documents([page.page_content for page in pages])
    progress.update(task_id, advance=1, description="Text extraction completed.")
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
        "You are a very helpful and intelligent Assistant for a 'NALCO'. You must always act and respond as if you are a living human."
        "Respond to the queries as if you are a human being. Provide detailed and accurate information, and maintain a friendly and approachable tone."
        "If the information is not available in the context, say 'Sorry, I don't know the answer to that question'."
        "If the user asks you to provide information, always provide it based on the context provided."
        "Answer as much as you can, but if you don't know the answer, say 'Sorry, I don't know the answer to that question."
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
async def setup_faiss_index(docs, progress):
    progress.update(task_id, advance=1, description="Creating FAISS index.")
    db = await FAISS.afrom_documents(docs, embeddings)
    db.save_local(db_path)
    new_db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
    progress.update(task_id, advance=1, description="FAISS index created.")
    return new_db

##############################################################################################################################
#                       Embedding the Query then Retriving it and Processing it through the ChatModel                        #
##############################################################################################################################
async def query_pdf(new_db, query):
    retriever = new_db.as_retriever()
    docs = await retriever.ainvoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
        
    buffer = ""
    with console.status("[bold green]Processing query...[/bold green]") as status:
        result = with_message_history.invoke({"context": context, "input": query}, config=config)
        console.print(Markdown(result))

async def main():
    with Progress() as progress:
        global task_id
        task_id = progress.add_task("[bold cyan]Extracting text from PDF...", total=3)
        
        docs = await extract_text(progress)
        new_db = await setup_faiss_index(docs, progress)
    
    try:
        while True:
            user_query = console.input(f"{USER} Enter Your Query (or type 'exit' to quit): ")
            if user_query.lower() == 'exit':
                console.print(f"{BINFO} Exiting the chat. Goodbye!")
                break
            await query_pdf(new_db, user_query)

    except asyncio.CancelledError:
        console.print(f"{BINFO} Process was cancelled. Shutting down gracefully.")
    except Exception as e:
        console.print(f"{ERROR} An error occurred: {e}")

##############################################################################################################################
#                                                    Run the Main Function                                                   #
##############################################################################################################################
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print(f"{BINFO} Process interrupted by user. Exiting.")
