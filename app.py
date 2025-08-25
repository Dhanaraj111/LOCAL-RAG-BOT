import streamlit as st
import time
import os
from pipeline import create_qa_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings

VECTOR_STORE_PATH = "vectorstore"


# --- Function to build vectorstore from uploaded PDFs ---
def build_vectorstore_from_pdfs(uploaded_files, vector_store_path=VECTOR_STORE_PATH):
    all_docs = []
    for uploaded_file in uploaded_files:
        loader = PyPDFLoader(uploaded_file)
        docs = loader.load()
        all_docs.extend(docs)

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(all_docs)

    # Create embeddings
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Build FAISS index
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(vector_store_path)

    return db, text_splitter


# --- Streamlit Page Setup ---
st.set_page_config(page_title="Local RAG Q&A Bot", page_icon="🧠")
st.title("🧠 Local RAG Q&A Bot with PDF Upload")
st.markdown(
    "Upload PDFs, create a local vectorstore, and ask questions about your documents."
)

# --- Sidebar ---
st.sidebar.header("Settings")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files", type=["pdf"], accept_multiple_files=True
)
rebuild_vectorstore = st.sidebar.button("Build/Update Vectorstore")

# --- Build or load vectorstore ---
if rebuild_vectorstore and uploaded_files:
    with st.spinner("Building vectorstore..."):
        db, text_splitter = build_vectorstore_from_pdfs(uploaded_files)
    st.sidebar.success("✅ Vectorstore built successfully!")
    st.sidebar.markdown(
        f"📏 Chunking parameters → size={text_splitter._chunk_size}, overlap={text_splitter._chunk_overlap}"
    )
    st.sidebar.markdown(f"📄 Total chunks: {len(db.index_to_docstore_id)}")

# Load QA chain
qa_chain = create_qa_chain(VECTOR_STORE_PATH)

st.sidebar.markdown(f"📊 Vector DB contains {len(qa_chain.retriever.vectorstore.index_to_docstore_id)} chunks")

# --- User Input ---
query = st.text_input("Enter your question:")

if query:
    start_time = time.time()

    # Run QA chain
    result = qa_chain.invoke({"query": query})

    end_time = time.time()
    latency = end_time - start_time

    # --- Show retrieved chunks ---
    st.subheader("🔎 Retrieved Chunks")
    for i, doc in enumerate(result["source_documents"], 1):
        st.markdown(f"**Chunk {i}:**")
        st.text(doc.page_content[:500] + " ...")

    # --- Show final answer ---
    st.subheader("💡 Answer")
    st.write(result["result"])

    st.markdown(f"⚡ Latency: {latency:.2f} seconds")
