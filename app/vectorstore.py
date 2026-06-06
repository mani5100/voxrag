from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


def build_vectorstore(docs, chunk_size=500, chunk_overlap=50):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    doc_splits = text_splitter.split_documents(docs)
    # embeddings = OpenAIEmbeddings()  # Commented out - using Google Gemini instead
    # embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # vector_store = FAISS.from_documents(doc_splits, embeddings)
    # return vector_store.as_retriever(search_kwargs={"k": 2})
    raise NotImplementedError("This function uses OpenAI embeddings. Use Google Gemini embeddings instead.")
