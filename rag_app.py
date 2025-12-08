from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager
from fastapi import UploadFile, File
from chatbot import build_rag_pipeline
from chatbot import load_any_document, chunk_single_doc, embed_chunks
import os
from agent import agent

from tools.retrieval_tool import retrieve_docs
import tools.retrieval_tool as retrieval_module


rag_chain = None  # will be loaded once rag_chain = None
vectorstore = None
embedding_manager = None
llm = None
prompt = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vectorstore, embedding_manager

    print("🚀 Loading RAG pipeline...")
    rag_chain, vectorstore, embedding_manager, llm, prompt = build_rag_pipeline()
    print("✅ RAG pipeline ready")

    # Inject objects into tool module
    retrieval_module.vectorstore = vectorstore
    retrieval_module.embedding_manager = embedding_manager

    yield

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

#without strands agent
"""#ask question endpoint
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
    }"""

@app.post("/ask")
async def ask_question(req: QuestionRequest):
    try:
        result = agent(req.question)

        message = result["message"]["content"][0]["text"] if isinstance(result, dict) else str(result)

        # Detect tool usage
        tool_used = False
        tool_query = None
        passages_count = 0

        metrics = result.get("metrics", {}).get("tool_metrics", {}) if isinstance(result, dict) else {}
        retrieve_tool_data = metrics.get("retrieve_docs")

        if retrieve_tool_data:
            tool_used = True
            tool_input = retrieve_tool_data.get("tool", {}).get("input", {})
            tool_query = tool_input.get("query", None)
            passages_count = retrieve_tool_data.get("call_count", 0)

        source_type = "RAG (Vector DB)" if tool_used else "LLM Only"

        return {
            "question": req.question,
            "answer": message,
            "source_type": source_type,
            "rag_details": {
                "tool_used": tool_used,
                "query_to_vector_db": tool_query,
                "passages_used": passages_count
            }
        }

    except Exception as e:
        return {"error": str(e)}

    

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
