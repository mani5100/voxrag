from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import warnings
from typing import List, Union
from app.models.schemas import (
    RetrievalRequest,
    LeadRequest,
    WebsiteUploadRequest,
)

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

app = FastAPI(title="ProspectPulse AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload_document")
async def upload_document(
    file: Union[UploadFile, List[UploadFile]] = File(...),
):
    from app.api.documents import upload_user_document as upload_doc
    return await upload_doc(file)

@app.post("/upload_from_websites")
async def upload_websites(request: WebsiteUploadRequest):
    from app.api.documents import upload_from_websites
    return await upload_from_websites(request)

@app.post("/retrieve")
async def retrieve(request: RetrievalRequest):
    from app.api.retrievals import retrieve_documents
    return await retrieve_documents(request)

@app.post("/leads")
async def save_lead_info(request: LeadRequest):
    from app.api.leads import save_lead
    return await save_lead(request)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)