from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings


def build_vectorstore(pdf_path, vector_store_path="vectorstore"):
    # Load documents
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)

    print(f"📏 Chunking parameters → size={text_splitter._chunk_size}, overlap={text_splitter._chunk_overlap}")

    print(f"📄 Total chunks created: {len(docs)}")

    # Create embeddings
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Build FAISS index
    db = FAISS.from_documents(docs, embeddings)

    # Save index locally
    db.save_local(vector_store_path)
    print(f"✅ Vectorstore saved at {vector_store_path}/")


if __name__ == "__main__":
    build_vectorstore(r"C:\Users\dhana\Downloads\Dhanaraj Manjalwa1 (1).pdf")  # replace with your PDF file

