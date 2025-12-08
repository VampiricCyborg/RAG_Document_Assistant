from strands import tool

# Shared objects will be injected later
vectorstore = None
embedding_manager = None

@tool
def retrieve_docs(query: str, top_k: int = 3) -> list[dict]:
    """
    Retrieve the most relevant document chunks from the vector DB.
    Returns metadata + snippet.
    """

    if vectorstore is None or embedding_manager is None:
        return [{"error": "Vector store not loaded"}]

    # Embed query
    query_embedding = embedding_manager.generate_embeddings([query])[0].tolist()

    # Query chroma
    results = vectorstore.collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    payload = []
    for i, (text, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        payload.append({
            "id": meta.get("doc_index", ""),
            "source": meta.get("source_file", "unknown"),
            "distance": float(dist),
            "snippet": text[:350].replace("\n", " "),
        })

    return payload
