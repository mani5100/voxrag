from langchain.tools import tool
from app.core.config import (supabase, genai_client)  # embeddings removed - using Google Gemini
import time
from app.services.vectorstore_service import check_user_has_documents
from app.services.reranked_service import rerank_with_cross_encoder

from typing import Optional


def create_retriever_tool(user_id: Optional[str] = None, force_user_kb: bool = False):
    """
    Create retriever tool for specific user or default KB
    
    Args:
        user_id: User ID
        force_user_kb: If True, force use of user KB (if available). 
                      If False, use default KB.
    """
    use_user_kb = False
    filter_user_id = None

    if force_user_kb and user_id:
        use_user_kb = check_user_has_documents(user_id)
        filter_user_id = user_id
    
    if not force_user_kb:
        # Use shared/default KB (no user filter)
        filter_user_id = None

    # kb_type = f"user-specific KB (user_id={user_id})" if use_user_kb else f"Admin-specific KB (user_id={filter_user_id})"
    
    @tool(response_format="content_and_artifact")
    def retrieve_documents(query: str):
        """Retrieve relevant documents from Supabase vector database based on semantic similarity."""
        # query_embedding = embeddings.embed_query(query)
        result = genai_client.models.embed_content(
            model="gemini-embedding-2-preview",
            contents=query,
            config={"output_dimensionality": 1536}
        )
        query_embedding = result.embeddings[0].values
        # print(f"Retrieving from {kb_type}...")
        
        start_retrieval = time.time()
        response = supabase.rpc(
            "match_documents",
            {
                "query_embedding": query_embedding,
                "match_count": 3,
                "filter": {}
            }
        ).execute()
        end_retrieval = time.time()
        print(f"Vector retrieval (DB call) took: {end_retrieval - start_retrieval:.4f} seconds")
        
        if not response.data:
            return "No matching documents found.", []
        
        # print(f"Got {len(response.data)} documents from {kb_type}")
        
        docs = [
            {
                "page_content": doc["content"],
                "metadata": doc["metadata"],
                "similarity": doc["similarity"]
            }
            for doc in response.data
        ]
        
        # Rerank and get top 3
        reranked = rerank_with_cross_encoder(query, docs)
        top_docs = reranked[:2]
        
        serialized = "\n\n".join(
            f"Rerank Score: {d['rerank_score']:.3f}\nSource: {d['metadata']}\nContent: {d['page_content']}"
            for d in top_docs
        )
        
        return serialized, top_docs
    
    return [retrieve_documents]