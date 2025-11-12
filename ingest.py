import os
from dotenv import load_dotenv
load_dotenv()  # Load .env variables

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores.redis import Redis
from .config import REDIS_URL, EMBEDDING_MODEL, INDEX_NAME


def ingest_data(data_dir="data"):
    """Load text files, split into chunks, and push to Redis."""
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"❌ Folder '{data_dir}' not found. Please create it and add .txt files.")

    # Load all .txt files
    docs = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".txt"):
            loader = TextLoader(os.path.join(data_dir, filename), encoding="utf-8")
            docs.extend(loader.load())

    if not docs:
        raise ValueError("❌ No text files found in 'data/' folder.")

    print(f"✅ Loaded {len(docs)} documents")

    # Split documents into smaller chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=10)
    chunks = splitter.split_documents(docs)
    print(f"✅ Split into {len(chunks)} chunks")

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Store chunks in Redis vectorstore
    Redis.from_documents(
        documents=chunks,
        embedding=embeddings,
        redis_url=REDIS_URL,
        index_name=INDEX_NAME
    )

    print("✅ Successfully ingested documents into Redis!")

if __name__ == "__main__":
    ingest_data()
