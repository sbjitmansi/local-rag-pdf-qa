import os
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from sentence_transformers import SentenceTransformer

class LocalEmbeddings:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

def get_vectorstore(persist_dir="./chroma_db"):
    embeddings = LocalEmbeddings()
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)

def load_docs(paths):
    docs = []
    for p in paths:
        if p.endswith(".pdf"):
            loader = PyPDFLoader(p)
        else:
            loader = TextLoader(p)
        docs.extend(loader.load())
    return docs

def chunk_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(docs)

def ingest(paths, persist_dir="./chroma_db"):
    vs = get_vectorstore(persist_dir)
    docs = load_docs(paths)
    chunks = chunk_docs(docs)
    vs.add_documents(chunks)
    vs.persist()
    return len(chunks)
