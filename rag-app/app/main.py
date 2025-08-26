from fastapi import FastAPI
from app.models import IngestRequest, ChatRequest, ChatResponse
from app.store import get_vectorstore, ingest
from app.rag import make_chain
import app.utils  # loads .env

app = FastAPI()

vs = get_vectorstore("./chroma_db")
chain = make_chain(vs)

@app.post("/ingest")
def ingest_endpoint(req: IngestRequest):
    added = ingest(req.paths, "./chroma_db")
    return {"chunks_added": added}

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    result = chain(req.question)
    return ChatResponse(answer=result["answer"], sources=result["sources"])
