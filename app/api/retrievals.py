from fastapi import HTTPException
from app.models.schemas import RetrievalRequest
from app.services.tools_service import create_retriever_tool
import time
import traceback


async def retrieve_documents(request: RetrievalRequest):
    """Direct retrieval endpoint - calls the retrieval tool directly"""
    try:
        start_time = time.time()
        
        # Create retriever tool with default KB
        tools = create_retriever_tool(
            user_id=None,
            force_user_kb=False
        )
        
        # The tools list contains the retrieve_documents tool
        retriever_tool = tools[0]
        
        # Invoke the tool directly (it's a sync function)
        result = retriever_tool.invoke({"query": request.query})
        
        end_time = time.time()
        retrieval_time = end_time - start_time
        
        # The tool returns (serialized_text, documents_list)
        if isinstance(result, tuple):
            serialized_text, documents = result
        else:
            # In case it only returns the text
            serialized_text = result
            documents = []
        
        print(f"Retrieval completed in {retrieval_time:.4f}s")
        
        # Return a simple, ProspectPulse AI-friendly response
        return {
            "success": True,
            "message": serialized_text if serialized_text else "No documents found",
            "result": serialized_text,
            "document_count": len(documents) if documents else 0
        }
        
    except Exception as e:
        print(f"Error in retrieve_documents: {str(e)}")
        traceback.print_exc()
        # Return error in a format voice agents can handle
        return {
            "success": False,
            "message": "Failed to retrieve documents",
            "error": str(e)
        }
