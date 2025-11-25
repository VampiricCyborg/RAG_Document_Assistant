from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager
from fastapi import UploadFile, File
from chatbot import build_rag_pipeline
from chatbot import load_any_document, chunk_single_doc, embed_chunks
import os

rag_chain = None  # will be loaded once rag_chain = None
vectorstore = None
embedding_manager = None
llm = None
prompt = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_chain, vectorstore, embedding_manager, llm, prompt
    print("🚀 Loading Files!")
    rag_chain, vectorstore, embedding_manager, llm, prompt = build_rag_pipeline()
    print("✅ RAG pipeline loaded successfully.")
    yield
    print("🛑 API shutting down...")


app = FastAPI(lifespan=lifespan)


class QuestionRequest(BaseModel):
    question: str


def format_docs_with_metadata(retrieved):
    docs = retrieved["documents"][0]
    metas = retrieved["metadatas"][0]
    dists = retrieved["distances"][0]

    blocks = []

    for doc, meta, dist in zip(docs, metas, dists):
        file = meta.get("source_file", "unknown")
        sim = 1 - dist
        snippet = doc[:350].replace("\n", " ")

        block = f"{file} | {sim:.2f}\n{snippet}"
        blocks.append(block)

    return "\n\n---\n\n".join(blocks)


#home endpoint
@app.get("/")
def home():
    return {"message": "RAG API is running!"}


#ask question endpoint
@app.post("/ask")
async def ask_question(req: QuestionRequest):
     # 1. Retrieve documents for citations
    retrieved = vectorstore.collection.query(
        query_texts=[req.question],
        n_results=3
    )
    # 2. Format context with metadata
    context = format_docs_with_metadata(retrieved)
    # 3. Get answer
    answer = rag_chain.invoke(req.question)

    return {
        "question": req.question,
        "answer": answer,
        "sources_used": context
    }


#upload document endpoint
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    # 1. Make sure uploads folder exists
    os.makedirs("uploads", exist_ok=True)

    # 2. Save file to disk
    filepath = f"uploads/{file.filename}"
    with open(filepath, "wb") as f:
        f.write(await file.read())

    # 3. Load document
    docs = load_any_document(filepath)
    if not docs:
        return {"error": "Unsupported or unreadable file"}

    # 4. Chunk
    chunks = []
    for d in docs:
        chunks.extend(chunk_single_doc(d))

    # 5. Embed
    embeddings = embed_chunks(chunks, embedding_manager)

    # 6. Add to vectorstore
    for doc, emb in zip(chunks, embeddings):
        vectorstore.add_single_document(doc, emb)

    return {
        "message": "File indexed successfully",
        "chunks_added": len(chunks)
    }
