import chromadb
from fastapi import FastAPI
from pydantic import BaseModel
from ollama import chat, embed

app = FastAPI()
collection = chromadb.PersistentClient(path="db").get_collection("shop")

class Question(BaseModel):
    question: str

@app.post("/ask")
def ask(data: Question):
    q = embed(model="nomic-embed-text", input=data.question).embeddings[0]
    info = "\n".join(collection.query(query_embeddings=[q], n_results=2)["documents"][0])
    prompt = f"Information:\n{info}\n\nUsing the information above, answer this question: {data.question}"
    response = chat(model="llama3.2:1b", messages=[{"role": "user", "content": prompt}])
    return {"answer": response.message.content, "found": info}

from fastapi.responses import FileResponse

@app.get("/")
def home():
    return FileResponse("index.html")
