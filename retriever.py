from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

def retrieve_docs(query, k=5):
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large"
    )

    db = FAISS.load_local("data/vector_db", embeddings, allow_dangerous_deserialization=True)
    docs = db.similarity_search(query, k=k)

    return docs
