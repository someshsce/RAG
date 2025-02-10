import os
import asyncio
import datetime
from rich.console import Console
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import SQLChatMessageHistory
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity

console = Console()

app = Flask(__name__)
app.config['JWT_SECRET_KEY'] = 'your_jwt_secret_key'
jwt = JWTManager(app)

users = {"admin": {"password": "admin@9"}}
user_faiss_indices = {}

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

db_path = "./faiss_index"
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="gemma:2b")
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a very helpful and intelligent Assistant for a 'NALCO'. You must always act and respond as if you are a living human."
              "Respond to the queries as if you are a human being. Provide detailed and accurate information, and maintain a friendly and approachable tone."
              "If the information is not available in the context, say 'Sorry, I don't know the answer to that question'."
              "If the user asks you to provide information, always provide it based on the context provided."
              "Answer as much as you can, but if you don't know the answer, say 'Sorry, I don't know the answer to that question."),
    "\n\n{context}\n\n",
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])
chain = prompt | llm | StrOutputParser()

def get_session_history(session_id):
    return SQLChatMessageHistory(session_id, connection="sqlite:///memory.db")

date = datetime.date.today().strftime("%A, %d %B %Y")
name = "ChatHistory"

configuration = {"configurable": {"session_id": f"{name}--{date}"}}

with_message_history = RunnableWithMessageHistory(    
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

async def extract_text(file_path):
    loader = PyPDFLoader(file_path, extract_images=True)
    pages = await loader.aload()
    
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        model_name="gpt-4",
        chunk_size=500,
        chunk_overlap=0,
        separators=["\n\n","\n"," ",".",",","\u200b","\uff0c","\u3001","\uff0e","\u3002","",],
    )
    docs = text_splitter.create_documents([page.page_content for page in pages])
    return docs

async def setup_faiss_index(docs):
    db = await FAISS.afrom_documents(docs, embeddings)
    db.save_local(db_path)
    new_db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
    return new_db

async def query_pdf(new_db, query):
    retriever = new_db.as_retriever()
    docs = await retriever.ainvoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    result = with_message_history.invoke({"context": context, "input": query}, config=configuration)
    return result

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    user = users.get(username)

    if user and user['password'] == password:
        access_token = create_access_token(identity=username)
        return jsonify(access_token=access_token)
    return jsonify({"message": "Invalid username or password"}), 401

@app.route('/logout', methods=['POST'])
@jwt_required()
def logout():
    return jsonify({"message": "Logout successful"})

@app.route('/fileupload', methods=['POST'])
@jwt_required()
def file_upload():
    current_user = get_jwt_identity()
    print(f"Current user: {current_user}")

    if 'file' not in request.files:
        return jsonify({"message": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"message": "No selected file"}), 400
    
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)
    
    docs = asyncio.run(extract_text(file_path))
    new_db = asyncio.run(setup_faiss_index(docs))
    
    user_faiss_indices[current_user] = new_db
    return jsonify({"message": "File uploaded and processed successfully"})

@app.route('/query', methods=['POST'])
@jwt_required()
def query():
    current_user = get_jwt_identity()
    data = request.json
    query_text = data.get('query')
    
    if current_user not in user_faiss_indices:
        return jsonify({"message": "No document uploaded"}), 400
    
    new_db = user_faiss_indices[current_user]
    result = asyncio.run(query_pdf(new_db, query_text))
    
    return jsonify({"answer": result})

if __name__ == '__main__':
    app.run(debug=False)
