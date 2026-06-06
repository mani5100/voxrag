from pydantic import BaseModel
from typing import Optional, List

class UploadRequest(BaseModel):
    user_id: Optional[str] = None  # None = default KB

class QueryRequest(BaseModel):
    query: str
    model: Optional[str] = "gpt-4o-mini"

class RetrievalRequest(BaseModel):
    query: str

class LeadRequest(BaseModel):
    name: str
    email: str

class WebsiteUploadRequest(BaseModel):
    urls: List[str]

class PromptRequest(BaseModel):
    name: str
    prompt: str
    user_id: Optional[str] = None

class EditPromptRequest(BaseModel):
    old_name: str
    new_name: str = None
    new_prompt: str = None
    user_id: Optional[str] = None

class PromptGenerationRequest(BaseModel):
    user_id: Optional[str] = None
    requirements: str