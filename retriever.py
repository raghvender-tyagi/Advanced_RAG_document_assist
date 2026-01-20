from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI
from langchain.retrievers.multi_query import MultiQueryRetriever
from typing import List
import numpy as np

class AdvancedRetriever:
    def __init__(self, vector_db_path="data/vector_db"):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
        self.db = FAISS.load_local(vector_db_path, self.embeddings, allow_dangerous_deserialization=True)
        self.llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
    
    def basic_retrieve(self, query: str, k: int = 5):
        """Basic similarity search - tumhara purana method"""
        return self.db.similarity_search(query, k=k)
    
    def mmr_retrieve(self, query: str, k: int = 5, fetch_k: int = 20, lambda_mult: float = 0.5):
        """
        Maximum Marginal Relevance - diverse results deta hai
        lambda_mult: 0 = max diversity, 1 = max relevance
        """
        return self.db.max_marginal_relevance_search(
            query, 
            k=k, 
            fetch_k=fetch_k,
            lambda_mult=lambda_mult
        )
    
    def score_based_retrieve(self, query: str, k: int = 5, score_threshold: float = 0.5):
        """Score ke saath results - threshold se filter kar sakte ho"""
        docs_and_scores = self.db.similarity_search_with_score(query, k=k)
        # Filter by score threshold
        filtered_docs = [
            (doc, score) for doc, score in docs_and_scores 
            if score <= score_threshold  # Lower score = more similar in FAISS
        ]
        return filtered_docs
    
    def multi_query_retrieve(self, query: str, k: int = 5):
        """
        Query ko multiple perspectives se dekh kar retrieve karta hai
        LLM se variations generate karta hai
        """
        retriever = self.db.as_retriever(search_kwargs={"k": k})
        multi_query_retriever = MultiQueryRetriever.from_llm(
            retriever=retriever,
            llm=self.llm
        )
        return multi_query_retriever.get_relevant_documents(query)
    
   def compressed_retrieve(self, query: str, k: int = 10):
    """
    Over-retrieve documents and compress them using LLM
    to return only the most relevant context.
    """

    # ---- Guard clause ----
    if not query or not query.strip():
        return []

    query = query.strip()

    # ---- Over-retrieval for better compression ----
    fetch_k = max(k * 3, k)

    base_retriever = self.db.as_retriever(
        search_kwargs={"k": fetch_k}
    )

    compressor = LLMChainExtractor.from_llm(self.llm)

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )

    try:
        docs = compression_retriever.get_relevant_documents(query)

        # Keep downstream prompt stable
        return docs[:k]

    except Exception:
        # Fallback to raw retrieval if compression fails
        raw_docs = base_retriever.get_relevant_documents(query)
        return raw_docs[:k]
    
    def hybrid_retrieve(self, query: str, k: int = 5, alpha: float = 0.5):
        """
        Semantic + keyword search ka combination
        alpha: 0 = pure keyword, 1 = pure semantic
        """
        # Semantic search
        semantic_docs = self.db.similarity_search(query, k=k*2)
        
        # Simple keyword matching score
        query_terms = set(query.lower().split())
        keyword_scored = []
        
        for doc in semantic_docs:
            doc_terms = set(doc.page_content.lower().split())
            keyword_score = len(query_terms.intersection(doc_terms)) / len(query_terms)
            keyword_scored.append((doc, keyword_score))
        
        # Sort by keyword score
        keyword_scored.sort(key=lambda x: x[1], reverse=True)
        
        # Combine both methods
        seen = set()
        results = []
        
        # Alternate between semantic and keyword results
        for i in range(min(k, len(semantic_docs))):
            if i < len(semantic_docs):
                doc = semantic_docs[i]
                doc_id = doc.page_content[:100]
                if doc_id not in seen:
                    results.append(doc)
                    seen.add(doc_id)
            
            if i < len(keyword_scored) and len(results) < k:
                doc = keyword_scored[i][0]
                doc_id = doc.page_content[:100]
                if doc_id not in seen:
                    results.append(doc)
                    seen.add(doc_id)
        
        return results[:k]
    
    def smart_retrieve(self, query: str, k: int = 5, method: str = "auto"):
        """
        Smart method selector - query ke basis pe best method choose karta hai
        
        Methods:
        - auto: automatically choose best method
        - basic: simple similarity search
        - mmr: diverse results
        - multi_query: multiple perspectives
        - compressed: best quality
        - hybrid: semantic + keyword
        """
        
        if method == "auto":
            # Query length se decide karo
            if len(query.split()) <= 3:
                method = "hybrid"  # Short queries ke liye hybrid best
            elif "different" in query.lower() or "various" in query.lower():
                method = "mmr"  # Diversity chahiye
            else:
                method = "multi_query"  # Complex queries
        
        method_map = {
            "basic": self.basic_retrieve,
            "mmr": self.mmr_retrieve,
            "multi_query": self.multi_query_retrieve,
            "compressed": self.compressed_retrieve,
            "hybrid": self.hybrid_retrieve
        }
        
        return method_map[method](query, k=k)


# Simple functions for backwards compatibility
def retrieve_docs(query, k=5):
    """Basic retrieval - purana method"""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    db = FAISS.load_local("data/vector_db", embeddings, allow_dangerous_deserialization=True)
    return db.similarity_search(query, k=k)


def advanced_retrieve_docs(query, k=5, method="auto"):
    """
    Advanced retrieval with multiple strategies
    
    Usage:
        # Auto mode (recommended)
        docs = advanced_retrieve_docs("your query", k=5)
        
        # Specific methods
        docs = advanced_retrieve_docs("query", k=5, method="mmr")
        docs = advanced_retrieve_docs("query", k=5, method="multi_query")
        docs = advanced_retrieve_docs("query", k=5, method="compressed")
        docs = advanced_retrieve_docs("query", k=5, method="hybrid")
    """
    retriever = AdvancedRetriever()
    return retriever.smart_retrieve(query, k=k, method=method)


# Example usage
if __name__ == "__main__":
    # Initialize
    retriever = AdvancedRetriever()
    
    query = "What is machine learning?"
    
    # Try different methods
    print("1. Basic Retrieval:")
    docs = retriever.basic_retrieve(query, k=3)
    print(f"Found {len(docs)} docs\n")
    
    print("2. MMR (Diverse Results):")
    docs = retriever.mmr_retrieve(query, k=3)
    print(f"Found {len(docs)} docs\n")
    
    print("3. Smart Auto-Select:")
    docs = retriever.smart_retrieve(query, k=3, method="auto")
    print(f"Found {len(docs)} docs\n")
    
    # Simple function call
    print("4. Simple Advanced Call:")
    docs = advanced_retrieve_docs(query, k=3)
    print(f"Found {len(docs)} docs")
