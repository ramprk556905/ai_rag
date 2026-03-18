from embedding_creator import embed
from db_connections import collection


def search(user_query):
    query_embedding = embed(user_query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=20
    )
    top_chunks = results['documents'][0][:5]
    context = '\n\n'.join(top_chunks)
    return context