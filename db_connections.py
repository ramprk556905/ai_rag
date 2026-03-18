import chromadb
from text_chunker import chunks
from embedding_creator import embed

client = chromadb.Client()
collection = client.create_collection('rag_docs')

collection.add(
    documents=[c.page_content for c in chunks],
    embeddings=[embed(c.page_content) for c in chunks],
    ids=[str(i) for i in range(len(chunks))]
)

def search(user_query):
    query_embedding = embed(user_query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=20
    )
    top_chunks = results['documents'][0][:5]
    context = '\n\n'.join(top_chunks)
    return context
