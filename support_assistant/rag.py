from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


DOCS_FOLDER = "docs"
DB_FOLDER = "chroma_db"


def load_documents():

    documents = []

    for file in Path(DOCS_FOLDER).glob("*.txt"):

        loader = TextLoader(str(file), encoding="utf-8")

        documents.extend(loader.load())

    return documents


def build_vector_database():

    documents = load_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    embedding_model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=DB_FOLDER
    )

    print("Vector Database Created Successfully!")

    return vector_db


if __name__ == "__main__":

    build_vector_database()