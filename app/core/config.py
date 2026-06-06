import os
from supabase import create_client
from sentence_transformers import CrossEncoder
from langchain_openai import OpenAIEmbeddings
from google import genai
from dotenv import load_dotenv
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_API_KEY")
RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY")
RAPIDAPI_HOST = os.getenv("RAPIDAPI_HOST")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Missing SUPABASE_URL or SUPABASE_KEY")

if not RAPIDAPI_KEY or not RAPIDAPI_HOST:
    raise ValueError("Missing RAPIDAPI_KEY or RAPIDAPI_HOST")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
SUPABASE_DB_URI = os.getenv("SUPABASE_DB_URI")

cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
# embeddings = OpenAIEmbeddings()  # Commented out - using Google Gemini instead
genai_client = genai.Client(api_key=GOOGLE_API_KEY)

PDF_DIR = os.getenv("PDF_DIR", "./data")

WEB_URLS = [
    "https://example.com/services/",
    "https://example.com/about/",
    "https://example.com/case-studies/",
    "https://example.com/blogs/",
]


from langchain_core.messages import HumanMessage, AIMessage
MEMORY_TABLE = "user_memories"  # make sure this table exists in Supabase

def save_memory(user_id: str | None, text: str):
    payload = {"memory_text": text}
    if user_id is not None:
        payload["user_id"] = user_id
    supabase.table(MEMORY_TABLE).insert(payload).execute()

def load_memories(user_id: str | None):
    if user_id is None:
        # return empty by default when no user specified
        return []
    result = supabase.table(MEMORY_TABLE).select("*").eq("user_id", user_id).execute()
    return [r["memory_text"] for r in result.data]

def to_lc_messages(raw_messages):

    print("Converting into langchain format...")
    converted = []
    for m in raw_messages:
        if m["role"] == "user":
            converted.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            converted.append(AIMessage(content=m["content"]))
    return converted