from dotenv import load_dotenv
from openai import OpenAI
from usery_query import search
from rag_prompt import build_prompt

load_dotenv()
client = OpenAI()

print("RAG Q&A (type 'exit' to quit)\n")

while True:
    user_query = input('Ask a question: ')
    if user_query.lower() == 'exit':
        print('Goodbye!')
        break

    context = search(user_query)
    prompt = build_prompt(context, user_query)

    response = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content': prompt}]
    )

    print(response.choices[0].message.content)
    print()
