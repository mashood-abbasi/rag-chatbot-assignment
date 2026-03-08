# ===============================
# IMPORTS
# ===============================

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ===============================
# ENV + STREAMLIT PAGE SETUP
# ===============================

load_dotenv()

st.set_page_config(
    page_title="RAG PDF Chatbot",
    layout="wide"
)

st.title("📝 RAG Q&A with Multiple PDFs + Chat History")


# ===============================
# SIDEBAR CONFIG
# ===============================

with st.sidebar:

    st.header("⚙️ Configuration")

    api_key_input = st.text_input(
        "Groq API Key",
        type="password"
    )

    st.caption("Upload PDFs and ask questions from them")

    if st.button("🧹 Clear Chat"):
        st.session_state.pop("chathistory", None)
        st.rerun()


# ===============================
# API KEY
# ===============================

api_key = api_key_input or os.getenv("GROQ_API_KEY")

if not api_key:
    st.warning("Please enter your Groq API Key or set GROQ_API_KEY in .env")
    st.stop()


# ===============================
# INITIALIZE EMBEDDINGS + LLM
# ===============================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True}
)

llm = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.3-70b-versatile"
)


# ===============================
# PDF UPLOAD
# ===============================

uploaded_files = st.file_uploader(
    "📚 Upload PDF files",
    type="pdf",
    accept_multiple_files=True
)

if not uploaded_files:
    st.info("Please upload one or more PDFs to begin.")
    st.stop()


# ===============================
# LOAD PDF DOCUMENTS
# ===============================

all_docs = []
tmp_paths = []

for pdf in uploaded_files:

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.write(pdf.getvalue())
    tmp.close()

    tmp_paths.append(tmp.name)

    loader = PyPDFLoader(tmp.name)
    docs = loader.load()

    for d in docs:
        d.metadata["source_file"] = pdf.name

    all_docs.extend(docs)

st.success(f"Loaded {len(all_docs)} pages from {len(uploaded_files)} PDFs")


# Clean temp files

for p in tmp_paths:
    try:
        os.unlink(p)
    except:
        pass


# ===============================
# TEXT SPLITTING
# ===============================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=120
)

splits = text_splitter.split_documents(all_docs)


# ===============================
# VECTOR DATABASE
# ===============================

vectorstore = Chroma.from_documents(
    splits,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20}
)

st.sidebar.write(f"🔍 Indexed {len(splits)} chunks")


# ===============================
# HELPER FUNCTION
# ===============================

def join_docs(docs, max_chars=7000):

    chunks = []
    total = 0

    for d in docs:

        piece = d.page_content

        if total + len(piece) > max_chars:
            break

        chunks.append(piece)
        total += len(piece)

    return "\n\n---\n\n".join(chunks)


# ===============================
# PROMPTS
# ===============================

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rewrite the user's latest question into a standalone search query using chat history context."
        "Return only the rewritten query."
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])


qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a STRICT RAG assistant. Answer ONLY using the provided context."
        "If answer is not found say:"
        "'Out of scope - not found in provided documents.'"
        "\n\nContext:\n{context}"
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])


# ===============================
# CHAT HISTORY STORAGE
# ===============================

if "chathistory" not in st.session_state:
    st.session_state.chathistory = {}


def get_history(session_id):

    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()

    return st.session_state.chathistory[session_id]


# ===============================
# CHAT UI
# ===============================

session_id = st.text_input("🆔 Session ID", value="default_session")

user_q = st.chat_input("Ask a question from the documents...")


# ===============================
# CHAT PROCESSING
# ===============================

if user_q:

    history = get_history(session_id)

    # rewrite query
    rewrite_msgs = contextualize_q_prompt.format_messages(
        chat_history=history.messages,
        input=user_q
    )

    standalone_q = llm.invoke(rewrite_msgs).content.strip()

    # retrieve docs
    docs = retriever.invoke(standalone_q)

    if not docs:

        answer = "Out of scope - not found in provided documents."

        st.chat_message("user").write(user_q)
        st.chat_message("assistant").write(answer)

        history.add_user_message(user_q)
        history.add_ai_message(answer)

        st.stop()

    # build context
    context_str = join_docs(docs)

    qa_msgs = qa_prompt.format_messages(
        chat_history=history.messages,
        input=user_q,
        context=context_str
    )

    answer = llm.invoke(qa_msgs).content


    st.chat_message("user").write(user_q)
    st.chat_message("assistant").write(answer)

    history.add_user_message(user_q)
    history.add_ai_message(answer)


    # Debug panel

    with st.expander("🔎 Debug: Query & Retrieval"):

        st.write("Rewritten Query:")
        st.code(standalone_q)

        st.write(f"Retrieved {len(docs)} chunks")


    with st.expander("📑 Retrieved Chunks"):

        for i, doc in enumerate(docs, 1):

            st.markdown(
                f"**{i}. {doc.metadata.get('source_file','Unknown')} (Page {doc.metadata.get('page','?')})**"
            )

            text_preview = doc.page_content[:500]

            if len(doc.page_content) > 500:
                text_preview += "..."

            st.write(text_preview)