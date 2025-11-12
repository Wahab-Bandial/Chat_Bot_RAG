import streamlit as st
from dotenv import load_dotenv
load_dotenv()  # Load .env variables

from langchain_community.vectorstores import Redis as RedisVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from config import GROQ_API_KEY, REDIS_URL, EMBEDDING_MODEL, INDEX_NAME


# -----------------------------
# Streamlit setup
# -----------------------------
st.set_page_config(page_title="WW3 RAG Chatbot", layout="wide")
st.title("🌍 WW3 RAG Chatbot")

# -----------------------------
# 1️⃣ Connect to Redis Vectorstore
# -----------------------------
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

vectorstore = RedisVectorStore.from_existing_index(
    embedding=embeddings,
    index_name=INDEX_NAME,
    redis_url=REDIS_URL,
    schema=None
)


# -----------------------------
# 2️⃣ Chat Interface
# -----------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("💬 Ask something about World War III:")

if st.button("Send") and user_input:
    # Retrieve top 3 chunks
    docs = vectorstore.similarity_search(user_input, k=3)
    context = "\n".join([doc.page_content for doc in docs])

    # Create the prompt
    prompt = f"""
You are a helpful assistant specializing in World War III.

Context:
{context}

Conversation history:
{st.session_state.chat_history[-10:]}

User: {user_input}
AI:
"""

    # Initialize Groq LLM
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7, api_key=GROQ_API_KEY)
    response = llm.invoke([HumanMessage(content=prompt)])
    answer = response.content

    # Store chat history
    st.session_state.chat_history.append(("You", user_input))
    st.session_state.chat_history.append(("WW3 Bot", answer))

# -----------------------------
# 3️⃣ Display conversation
# -----------------------------
for sender, message in st.session_state.chat_history[-10:]:
    if sender == "You":
        st.markdown(f"**🧑 {sender}:** {message}")
    else:
        st.markdown(f"**🤖 {sender}:** {message}")
