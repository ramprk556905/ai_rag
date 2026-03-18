def build_prompt(context, user_query):
    return f'''Answer ONLY using the context below.
If the answer is not present, Say "I don't know"
Context:{context}
Question:{user_query}'''
