from fastapi import UploadFile, File, Form, HTTPException
from app.core.config import supabase
from app.services.data_loader_service import read_uploaded_file, clean_text, load_from_websites, clean_metadata
from app.services.vectorstore_service import create_or_load_vectorstore
from langchain_core.documents import Document
from app.models.schemas import WebsiteUploadRequest
import os
from typing import List, Union

async def upload_user_document(
    file: Union[UploadFile, List[UploadFile]] = File(...),
):
    successful_uploads = []
    failed_uploads = []
    documents = []
    
    try:
        # Handle both single file and multiple files dynamically
        files_to_process = file if isinstance(file, list) else [file]
        
        for current_file in files_to_process:
            try:
                content = await current_file.read()

                # Save to temporary file for processing
                temp_path = f"/tmp/{current_file.filename}"
                with open(temp_path, "wb") as f:
                    f.write(content)

                # Extract text from file
                text = read_uploaded_file(temp_path)
                text = clean_text(text)

                # Create document for vectorstore
                doc = Document(
                    page_content=text,
                    metadata={"source": current_file.filename}
                )
                documents.append(doc)

                # Clean up temp file
                os.remove(temp_path)
                successful_uploads.append(current_file.filename)

            except Exception as file_error:
                failed_uploads.append({"filename": current_file.filename, "error": str(file_error)})
                continue

        # Batch add all documents to vectorstore (stores in documents table)
        if documents:
            create_or_load_vectorstore(documents)

        return {
            "status": "completed",
            "successful_uploads": successful_uploads,
            "failed_uploads": failed_uploads,
            "total_processed": len(successful_uploads),
            "total_failed": len(failed_uploads)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

async def upload_from_websites(request: WebsiteUploadRequest):
    """Upload and process documents from website URLs"""
    successful_uploads = []
    failed_uploads = []
    documents = []
    
    try:
        for url in request.urls:
            try:
                # Load documents from website
                docs = load_from_websites([url])
                
                # Clean and prepare documents
                for doc in docs:
                    # Clean page content
                    doc.page_content = clean_text(doc.page_content)
                    
                    # Clean metadata and ensure source is set to the URL
                    doc.metadata = clean_metadata(doc.metadata) or {}
                    doc.metadata["source"] = url
                    
                    documents.append(doc)
                
                successful_uploads.append(url)
                
            except Exception as url_error:
                failed_uploads.append({"url": url, "error": str(url_error)})
                continue
        
        # Batch add all documents to vectorstore (stores in documents table)
        if documents:
            create_or_load_vectorstore(documents)
        
        return {
            "status": "completed",
            "successful_uploads": successful_uploads,
            "failed_uploads": failed_uploads,
            "total_processed": len(successful_uploads),
            "total_failed": len(failed_uploads)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def get_user_documents():
    """Get all uploaded documents from the documents table"""
    res = supabase.table("documents").select("id, filename, created_at").execute()
    return {"documents": res.data}

def download_user_document(file_id: str):
    """Get document content by ID"""
    record = supabase.table("documents").select("*").eq("id", file_id).execute()

    if not record.data or len(record.data) == 0:
        raise HTTPException(status_code=404, detail="File not found")

    document = record.data[0]

    return {
        "id": document["id"],
        "filename": document.get("filename"),
        "content": document.get("content"),
        "metadata": document.get("metadata"),
        "created_at": document.get("created_at")
    }

def delete_user_document(file_id: str):
    """Delete document by ID"""
    print(f"Deleting document -----------> {file_id}")
    record = supabase.table("documents").select("*").eq("id", file_id).execute()

    if not record.data or len(record.data) == 0:
        raise HTTPException(status_code=404, detail="Document not found")

    # Delete the document and all its chunks
    supabase.table("documents").delete().eq("id", file_id).execute()

    return {"status": "deleted"}

def admin_delete_user(target_user_id: str):
    """Admin function to delete all documents (deprecated - user_id removed)"""
    # Since we removed user_id dependency, this function is deprecated
    # Return empty response
    return {"status": "deprecated", "message": "User-specific deletion no longer applicable", "files_deleted": 0}