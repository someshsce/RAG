import asyncio
import datetime
import secrets
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, Form, Header
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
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
#                                        Initialize FastAPI and Basic Auth                                                   #
##############################################################################################################################
app = FastAPI()
security = HTTPBasic()
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

users_db = {
    "admin": "admin_password"
}

sessions = {}

def get_current_user(credentials: HTTPBasicCredentials = Depends(security)):
    correct_username = credentials.username in users_db
    correct_password = credentials.password == users_db.get(credentials.username)
    if not (correct_username and correct_password):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    return credentials.username

def get_session_user(token: str):
    if token not in sessions:
        raise HTTPException(status_code=401, detail="Invalid or expired session token")
    return sessions[token]

def create_session(username: str):
    token = secrets.token_hex(16)
    sessions[token] = username
    return token

def delete_session(token: str):
    sessions.pop(token, None)

##############################################################################################################################
#                                        Initialize the Variables and Paths for the PDF                                      #
##############################################################################################################################
db_path = "./faiss_index"

##############################################################################################################################
#                  Extracting the Text from the PDF, Save into a txt file and Splitting it into the Chunks                   #
##############################################################################################################################
async def extract_text(progress, file_path):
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
    
    result = await with_message_history.ainvoke({"context": context, "input": query}, config=config)
    return result

async def answer_question(context, question):
    result = await with_message_history.ainvoke({"context": context, "input": question}, config=config)
    return result

##############################################################################################################################
#                                           FastAPI Endpoints                                                                #
##############################################################################################################################
class QueryRequest(BaseModel):
    query: str

class AnswerRequest(BaseModel):
    question: str
    context: str

@app.post("/login")
async def login(credentials: HTTPBasicCredentials = Depends(security)):
    username = get_current_user(credentials)
    token = create_session(username)
    return {"token": token}

@app.post("/logout")
async def logout(token: str = Form(...)):
    delete_session(token)
    return {"message": "Logged out successfully"}

@app.post("/upload")
async def upload_file(token: str = Form(...), file: UploadFile = File(...)):
    username = get_session_user(token)
    file_path = f"./uploads/{file.filename}"
    
    with open(file_path, "wb") as f:
        f.write(file.file.read())
    
    with Progress() as progress:
        global task_id
        task_id = progress.add_task("[bold cyan]Extracting text from PDF...", total=3)
        docs = await extract_text(progress, file_path)
        global new_db
        new_db = await setup_faiss_index(docs, progress)
    
    return {"message": "File uploaded and processed successfully"}

@app.post("/query")
async def query_endpoint(request: QueryRequest, authorization: str = Header(None)):
    token = authorization.split(" ")[1] if authorization else None
    username = get_session_user(token)
    response = await query_pdf(new_db, request.query)
    return {"response": response}

@app.post("/answer")
async def answer_endpoint(request: AnswerRequest, authorization: str = Header(None)):
    token = authorization.split(" ")[1] if authorization else None
    username = get_session_user(token)
    result = await answer_question(request.context, request.question)
    return {"answer": result}

##############################################################################################################################
#                                                    Run the FastAPI Application                                             #
##############################################################################################################################
@app.on_event("startup")
async def startup_event():
    with Progress() as progress:
        global task_id
        console.print("[bold green]Server started and ready to accept requests[/bold green]")

if __name__ == "__main__":
    import uvicorn
    try:
        uvicorn.run(app, host="0.0.0.0", port=8000)
    except KeyboardInterrupt:
        console.print(f"{BINFO} Process interrupted by user. Exiting.")
