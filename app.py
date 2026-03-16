import uuid
import streamlit as st
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from src.embeddings import get_embeddings
from src.vectorstore import load_vectorstore
from src.retriever import get_retriever
from src.prompts import get_prompt
from src.memory import get_memory, clear_memory
from src.chains import create_rag_chain

st.set_page_config(page_title="LexAid | Legal Awareness Assistant",
    page_icon="⚖️", layout="wide", initial_sidebar_state="expanded")

load_dotenv()

# Session State
if "user_id" not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "gemini_key" not in st.session_state:
    st.session_state.gemini_key = ""

with st.sidebar:
    st.title("⚖️ LexAid"); st.divider()

    st.markdown("**🔑 Gemini API Key**")
    gemini_key = st.text_input("Enter Gemini API key",
        value=st.session_state.gemini_key, type="password",
        label_visibility="collapsed")
    
    if gemini_key:
        st.session_state.gemini_key = gemini_key

    st.caption("[Get a Gemini API key →](https://aistudio.google.com/welcome?utm_source=google&utm_medium=cpc&utm_campaign=Cloud-SS-DR-AIS-FY26-global-gsem-1713578&utm_content=text-ad&utm_term=KW_google%20studio&gad_source=1&gad_campaignid=23417416052&gbraid=0AAAAACn9t64HD8qfWmZu2FI6xkUD1qjUv&gclid=CjwKCAiA2PrMBhA4EiwAwpHyC8KTuCxOTPWJxpS0wEg-WZUswZ6sMqks9ViXOYCXoDpV_tP2cbRmBBoCxb4QAvD_BwE)")
    st.divider()

    if st.button("New Thread", use_container_width=True):
        clear_memory(st.session_state.user_id)
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.write("Built with 💫 by [Vignesh Kalla](https://www.linkedin.com/in/vignesh-kalla-586213329/)")

# Header
st.markdown("<h1 style='text-align:center'>LexAid — Legal Awareness Assistant</h1>",unsafe_allow_html=True)
st.caption("Ask legal questions in simple language. "
           "Answers are strictly grounded in official documents with citations.")
st.divider()

# API Key Guard
if not st.session_state.gemini_key:
    st.warning("Please enter your Gemini API key in the sidebar.")
    st.stop()

# Load RAG Pipeline
@st.cache_resource(show_spinner=False)
def load_rag():
    embeddings = get_embeddings()
    vectorstore = load_vectorstore(embeddings)
    retriever = get_retriever(vectorstore)
    prompt = get_prompt()
    return retriever, prompt

retriever, prompt = load_rag()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash",
    temperature=0.2, google_api_key=st.session_state.gemini_key)

rag_chain = create_rag_chain(llm=llm, retriever=retriever,
                    prompt=prompt,  get_memory=get_memory)

# Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input
query = st.chat_input("Ask a legal question...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching legal documents…"):
            try:
                answer = rag_chain.invoke(
                    {"query": query},
                    config={
                        "configurable": {
                            "session_id": st.session_state.user_id
                        }
                    },
                )

                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                st.exception(e)