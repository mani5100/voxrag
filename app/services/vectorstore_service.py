import os
from supabase import create_client
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import supabase, genai_client  # embeddings removed - using Google Gemini
from typing import Optional
import uuid 

def clean_metadata(docs):
    cleaned_docs = []
    for doc in docs:
        meta = doc.metadata or {}
        doc.metadata = {k: str(v) for k, v in meta.items() if v}
        cleaned_docs.append(doc)
    return cleaned_docs

def create_or_load_vectorstore(docs=None, user_id: Optional[str] = None):
    """
    Create or load vectorstore
    Note: user_id parameter kept for backward compatibility but not used
    """
    table_name = "documents"

    if docs:
        # Split documents into chunks
        print("Splitting docs...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=50
        )
        chunks = text_splitter.split_documents(docs)

        # Attach source metadata (do not force user_id)
        for chunk in chunks:
            chunk.metadata = chunk.metadata or {}

        # Prepare data for direct insertion
        print("Rows...")
        rows_to_insert = []
        for chunk in chunks:
            # Use Google Gemini embeddings
            result = genai_client.models.embed_content(
                model="gemini-embedding-2-preview",
                contents=chunk.page_content,
                config={"output_dimensionality": 1536}
            )
            chunk_embedding = result.embeddings[0].values
            
            row = {
                "id": str(uuid.uuid4()),  # Generate UUID for each chunk
                "content": chunk.page_content,
                "metadata": chunk.metadata,
                "embedding": chunk_embedding,
                "filename": chunk.metadata.get("source", "unknown"),  # Extract filename from metadata
            }
            rows_to_insert.append(row)

        # Insert into Supabase
        print("Starting storing...")
        res = supabase.table(table_name).insert(rows_to_insert).execute()

        print(f"Inserted {len(chunks)} document chunks into Supabase")

        # Create vectorstore from inserted documents
        # vectorstore = SupabaseVectorStore(
        #     embedding=embeddings,  # Not needed - using Google Gemini embeddings
        #     client=supabase,
        #     table_name=table_name,
        # )
        vectorstore = None  # Not used - embeddings handled manually with Google Gemini

    else:
        # Just load existing vectorstore
        # vectorstore = SupabaseVectorStore(
        #     embedding=embeddings,  # Not needed - using Google Gemini embeddings
        #     client=supabase,
        #     table_name=table_name,
        # )
        vectorstore = None  # Not used - embeddings handled manually with Google Gemini
        print("Loaded existing Supabase vector store.")

    # return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    return None  # Not used - retrieval handled directly with supabase.rpc()

def get_vectorstore(docs=None):
    table_name = "documents"
    # vectorstore = SupabaseVectorStore(
    #     embedding=embeddings,  # Not needed - using Google Gemini embeddings
    #     client=supabase,
    #     table_name=table_name,
    # )
    print("Supabase vector store loaded successfully.")
    return None  # Not used - embeddings handled manually with Google Gemini


def load_vectorstore():
    table_name = "documents"
    # vectorstore = SupabaseVectorStore(
    #     embedding=embeddings,  # Not needed - using Google Gemini embeddings
    #     client=supabase,
    #     table_name=table_name,
    # )
    vectorstore = None  # Not used - embeddings handled manually with Google Gemini
    print("Supabase vector store loaded successfully.")
    return vectorstore



def add_prompt(name: str, prompt: str, user_id: Optional[str] = None):
    query = supabase.table("prompts").select("id").eq("name", name)
    if user_id is not None:
        query = query.eq("user_id", user_id)
    existing = query.execute()

    if existing.data:
        return {"error": f"Prompt '{name}' already exists for this user."}

    payload = {"name": name, "prompt": prompt}
    if user_id is not None:
        payload["user_id"] = user_id

    res = supabase.table("prompts").insert(payload).execute()

    return {"message": f"Prompt '{name}' added successfully.", "data": res.data}

def get_prompts(user_id: Optional[str] = None):
    query = supabase.table("prompts").select("id, name, prompt, is_active")
    if user_id is not None:
        query = query.eq("user_id", user_id)
    res = query.execute()
    return {"prompts": res.data or []}



def edit_prompt(old_name: str, new_prompt: str, user_id: Optional[str] = None):
    query = supabase.table("prompts").select("id").eq("name", old_name)
    if user_id is not None:
        query = query.eq("user_id", user_id)
    existing = query.execute()

    if not existing.data:
        return {"error": f"Prompt '{old_name}' not found for this user."}

    update_data = {"prompt": new_prompt}

    q = supabase.table("prompts").update(update_data).eq("name", old_name)
    if user_id is not None:
        q = q.eq("user_id", user_id)
    res = q.execute()

    return {"message": f"Prompt '{old_name}' updated successfully.", "data": res.data}



def delete_prompt(name: str, user_id: Optional[str] = None):
    query = supabase.table("prompts").select("id").eq("name", name)
    if user_id is not None:
        query = query.eq("user_id", user_id)
    existing = query.execute()

    if not existing.data:
        return {"error": f"Prompt '{name}' not found for this user."}

    q = supabase.table("prompts").delete().eq("name", name)
    if user_id is not None:
        q = q.eq("user_id", user_id)
    q.execute()

    return {"message": f"Prompt '{name}' deleted successfully."}



def set_active_prompt(name: str, user_id: Optional[str] = None):
    q = supabase.table("prompts").update({"is_active": False})
    if user_id is not None:
        q = q.eq("user_id", user_id)
    q.execute()

    target = supabase.table("prompts").update({"is_active": True}).eq("name", name)
    if user_id is not None:
        target = target.eq("user_id", user_id)
    res = target.execute()

    if not res.data:
        return {"error": f"Prompt '{name}' not found for this user."}

    return {"message": f"Prompt '{name}' set as active."}



def get_active_prompt(user_id: Optional[str] = None):
    query = supabase.table("prompts").select("name, prompt").eq("is_active", True).limit(1)
    if user_id is not None:
        query = query.eq("user_id", user_id)
    res = query.execute()

    if not res.data:
        return {"error": "No active prompt found."}

    return {"active_prompt": res.data[0]}

def log_model_usage(user_id: Optional[str], model_name: str, input_tokens: int, output_tokens: int, query: str = None, ai_response: str = None):
    """Log model usage to the database"""
    from app.utils.helpers import calculate_cost
    try:
        user_data = {}
        if user_id is not None:
            user_res = supabase.table("users").select("name, department, organization").eq("id", user_id).single().execute()
            user_data = user_res.data if user_res.data else {}
        
        estimated_cost = calculate_cost(model_name, input_tokens, output_tokens)
        
        supabase.table("user_model_usage").insert({
            "user_id": user_id,
            "user_name": user_data.get("name"),
            "department": user_data.get("department"),
            "organization": user_data.get("organization"),
            "model_name": model_name,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost": estimated_cost,
            "user_query": query,
            "ai_response": ai_response
        }).execute()
    except Exception as e:
        print(f"Error logging model usage: {e}")


def check_user_has_documents(user_id: Optional[str]) -> bool:
    """Check if user has their own KB"""
    if user_id is None:
        return False
    response = supabase.table("documents").select("id").eq("user_id", user_id).limit(1).execute()
    return len(response.data) > 0

def check_user_has_access_to_default(user_id: Optional[str])-> bool:
    """
    Docstring for check_user_has_access_to_default
    
    :param user_id: Description
    :type user_id: str
    :return: Description
    :rtype: bool
    """
    if user_id is None:
        return False
    response = supabase.table("kb_accesses").select("has_access_to_default_kb").eq("user_id", user_id).execute()
    if response.data and response.data[0]["has_access_to_default_kb"]:
        return True
    else:
        return False

def get_admin_user_id():
    """
    Docstring for get_admin_user_id
    """
    res = supabase.table("users").select("id").eq("role", "admin").single().execute()

    return res.data["id"]

def fetch_conversation_messages(conversation_id: str, limit: int = 10):
    print("fetching current conversations last 10 messages...")
    try:
        response = (
        supabase
        .table("messages")
        .select("role, content")
        .eq("conversationId", conversation_id)
        .order("createdAt", desc=False)
        .limit(limit)
        .execute()
    )
    except ValueError as  e:
        print("Error invalid.. Something", e)

    return [{"role": row["role"], "content": row["content"]} for row in response.data]
