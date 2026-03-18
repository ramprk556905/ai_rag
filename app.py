import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from rag_prompt import build_prompt, SYSTEM_PROMPT

load_dotenv()

# --- Page config ---
st.set_page_config(
    page_title="AI Document Q&A",
    page_icon="🔍",
    layout="centered"
)

# --- Custom CSS for modern look ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }

    .main-header h1 {
        font-size: 2rem;
        font-weight: 600;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }

    .main-header p {
        color: #888;
        font-size: 0.95rem;
    }

    .chat-message {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 0.75rem;
        line-height: 1.6;
        font-size: 0.95rem;
    }

    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: 15%;
        border-bottom-right-radius: 4px;
    }

    .assistant-message {
        background: #f0f2f6;
        color: #1a1a2e;
        margin-right: 15%;
        border-bottom-left-radius: 4px;
        border: 1px solid #e0e3e8;
    }

    .status-badge {
        display: inline-block;
        background: #e8f5e9;
        color: #2e7d32;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
    }

    div[data-testid="stChatInput"] textarea {
        font-size: 0.95rem !important;
    }

    .stSpinner > div {
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# --- Load RAG components (cached so it runs only once) ---
@st.cache_resource(show_spinner="Loading documents and building index...")
def load_rag():
    from db_connections import collection, search
    return search


search = load_rag()
client = OpenAI()


# --- Header ---
st.markdown("""
<div class="main-header">
    <h1>AI Document Q&A</h1>
    <p>Ask anything about your document — powered by RAG + GPT-4o-mini</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<span class="status-badge">Document loaded</span>', unsafe_allow_html=True)
st.divider()


# --- Chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    css_class = "user-message" if msg["role"] == "user" else "assistant-message"
    icon = "You" if msg["role"] == "user" else "AI"
    st.markdown(
        f'<div class="chat-message {css_class}"><strong>{icon}</strong><br>{msg["content"]}</div>',
        unsafe_allow_html=True
    )


# --- Chat input ---
if user_query := st.chat_input("Ask a question about your document..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.markdown(
        f'<div class="chat-message user-message"><strong>You</strong><br>{user_query}</div>',
        unsafe_allow_html=True
    )

    # Generate answer
    with st.spinner("Searching document and generating answer..."):
        context = search(user_query)
        prompt = build_prompt(context, user_query)

        # Build messages with chat history for follow-up understanding
        api_messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
        for msg in st.session_state.messages[:-1]:  # all previous messages
            api_messages.append({'role': msg['role'], 'content': msg['content']})
        api_messages.append({'role': 'user', 'content': prompt})

        response = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=api_messages
        )
        answer = response.choices[0].message.content

    # Show assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.markdown(
        f'<div class="chat-message assistant-message"><strong>AI</strong><br>{answer}</div>',
        unsafe_allow_html=True
    )


# --- Sidebar ---
with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "This app uses **Retrieval-Augmented Generation** to answer "
        "questions from your uploaded document."
    )
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown(
        "1. Document is split into chunks\n"
        "2. Chunks are embedded using OpenAI\n"
        "3. Your question is matched to relevant chunks\n"
        "4. GPT-4o-mini answers using those chunks"
    )
    st.markdown("---")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
