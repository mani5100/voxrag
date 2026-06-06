# ProspectPulse AI SDR Assistant - Backend API

## Project Overview

- The ProspectPulse AI SDR Assistant is a comprehensive AI-powered Sales Development Representative system that combines a **FastAPI backend** with a **Next.js frontend** featuring **VAPI voice integration**. 
- The backend provides intelligent conversational AI, document processing, and RAG (Retrieval-Augmented Generation) capabilities specifically optimized for voice interactions. 
- The system uses Supabase (PostgreSQL with pgvector) for database operations and vector storage, enabling real-time semantic search and natural voice conversations powered by LangChain, LangGraph, and VAPI.

### [SYSTEM ARCHITECTURE](SystemArchitecture.md)

## Tech Stack

### Backend (Python FastAPI)

- **Framework**: FastAPI (Python 3.13)
- **Database**: Supabase (PostgreSQL with pgvector extension)
- **Migrations**: Alembic 1.17.2 with SQLModel
- **Vector Storage**: pgvector with 1536-dimensional embeddings
- **Document Processing**: PDF extraction, web scraping, text preprocessing, recursive chunking
- **Conversation Management**: LangGraph with AsyncPostgresSaver for checkpointing
- **Embeddings**: OpenAI Embeddings (text-embedding-ada-002)
- **Reranking**: Cross-encoder models (ms-marco-MiniLM-L-6-v2) for result refinement
- **Search Tools**: DuckDuckGo search, LinkedIn scraper via RapidAPI
- **LLM Models**: GPT-4o, GPT-4o-mini

### Frontend (Next.js + VAPI)

- **Framework**: Next.js 15 with TypeScript
- **Voice AI**: VAPI Web SDK (@vapi-ai/web)
- **Styling**: Tailwind CSS with dark mode support
- **Real-time**: Live transcription display and volume visualization
- **UI/UX**: Draggable floating widget, responsive design

## Key Features

### Voice Interaction

- 🎤 **Real-time Voice Conversations**: Natural voice interactions powered by VAPI
- 📝 **Live Transcription**: Real-time display of user and assistant speech
- 🔊 **Volume Visualization**: Dynamic audio level indicators with visual feedback
- 🎨 **Intelligent UI States**: Visual differentiation between user speaking, agent speaking, and listening states

### AI & Knowledge Management

- 📄 **Document Upload & Processing**: Upload PDF documents and websites for knowledge base enrichment
- 🔍 **Semantic Search**: Vector similarity search with cross-encoder reranking for accurate results
- 💬 **Conversational AI**: Stateful conversations with LangGraph checkpointing and thread management
- 🔄 **Streaming Responses**: Real-time token streaming with partial response recovery for resilient connections
- 🛠️ **Multi-Tool Integration**: Knowledge base retrieval, DuckDuckGo web search, and LinkedIn profile scraping
- 📊 **Voice-Optimized Responses**: API responses designed specifically for voice agent consumption

### SDR-Specific Capabilities

- 📧 **Email Strategy Generation**: Intelligent email response recommendations based on lead context
- 🔗 **LinkedIn Lead Analysis**: Automated LinkedIn profile scraping and outreach strategy generation
- 👤 **Lead Management**: Capture and store lead information (name, email) with deduplication
- 🎯 **Intent Analysis**: Automatic classification of lead intent, buying stage, and objections
- 💼 **Case Study Retrieval**: Context-aware retrieval of relevant case studies and success metrics

## Prerequisites

### Backend (FastAPI)

- Python 3.13+
- uv package installer (recommended) or pip
- Supabase account and project
- PostgreSQL database with pgvector extension enabled
- OpenAI API key for embeddings and LLM
- RapidAPI key for LinkedIn scraping
- Session Pooler connection string from Supabase

### Frontend (Next.js + VAPI)

- Node.js 18.17 or later
- VAPI account with Public Key and Assistant ID
- Modern browser with microphone support
- HTTPS enabled (required for microphone access in production)

## 🚀 For New Users (First-Time Setup)

**Important**: This repository does **NOT** include database credentials or data. Each user must set up their own database and API keys.

### What You Need to Know

1. **Database is NOT Included**:
   - The `.env` file with credentials is excluded from Git (in `.gitignore`)
   - You cannot access the original developer's database
   - You must create your own Supabase project

2. **Your Documents are Private**:
   - Each deployment uses its own isolated database
   - Documents you upload will only be in YOUR database
   - No data is shared between different installations

3. **You Need Your Own API Keys**:
   - **Supabase**: Project credentials (URL, keys, database URI)
   - **OpenAI**: API key for embeddings and LLM
   - **VAPI**: Public key and Assistant ID for voice functionality
   - **RapidAPI**: Key for LinkedIn scraping (optional but recommended)

4. **Two-Part System**:
   - **Backend (FastAPI)**: Handles AI processing, document management, and API endpoints
   - **Frontend (Next.js)**: Provides voice interface using VAPI Web SDK

### Quick Start Checklist

Follow these steps to get your own instance running:

#### ☐ Step 1: Create Supabase Project

1. Go to [supabase.com](https://supabase.com) and sign up/login
2. Create a new project
3. Wait for the project to be provisioned (~2 minutes)
4. Go to **Project Settings** → **API**
5. Copy these values:
   - Project URL (`SUPABASE_URL`)
   - Anon/Public Key (`SUPABASE_KEY`)
   - Service Role Key (`SUPABASE_SERVICE_KEY`)
6. Go to **Project Settings** → **Database**
7. Copy the **Session Pooler** connection string (for migrations)

#### ☐ Step 2: Get OpenAI API Key

1. Go to [platform.openai.com](https://platform.openai.com)
2. Sign up or login
3. Navigate to API Keys section
4. Create a new API key
5. Copy and save it securely

#### ☐ Step 2a: Get VAPI Credentials (Voice Functionality)

1. Go to [vapi.ai](https://vapi.ai) and sign up/login
2. Create a new assistant in the dashboard
3. Configure the assistant:
   - Set the voice model and voice type
   - Define the system prompt (SDR assistant behavior)
   - Configure function calling for backend integration
4. Copy these values:
   - Public Key (`NEXT_PUBLIC_VAPI_PUBLIC_KEY`)
   - Assistant ID (`NEXT_PUBLIC_VAPI_ASSISTANT_ID`)

#### ☐ Step 2b: Get RapidAPI Key (LinkedIn Scraping - Optional)

1. Go to [rapidapi.com](https://rapidapi.com)
2. Sign up or login
3. Subscribe to a LinkedIn scraping API
4. Copy:
   - API Key (`RAPIDAPI_KEY`)
   - API Host (`RAPIDAPI_HOST`)

#### ☐ Step 3: Configure Backend Environment Variables

1. Navigate to the backend directory:

   ```bash
   cd voice-agent-backend
   ```

2. Copy the example environment file:

   ```bash
   cp .env.example .env
   ```

3. Edit `.env` and fill in YOUR credentials:

   ```bash
   # Supabase Configuration (from Step 1)
   SUPABASE_URL=https://your-project-ref.supabase.co
   SUPABASE_API_KEY=your_anon_key_here
   SUPABASE_SERVICE_KEY=your_service_role_key_here

   # Database Connection (Session Pooler from Step 1)
   SUPABASE_DB_URI=postgresql://postgres.[project-ref]:[password]@aws-0-[region].pooler.supabase.com:6543/postgres

   # OpenAI API Key (from Step 2)
   OPENAI_API_KEY=sk-your-openai-key-here

   # RapidAPI Configuration (from Step 2b - Optional)
   RAPIDAPI_KEY=your_rapidapi_key_here
   RAPIDAPI_HOST=your_rapidapi_host_here

   # Optional Configuration
   ALLOWED_FILE_TYPES=pdf
   DEFAULT_MODEL=gpt-4o-mini
   ```

#### ☐ Step 3a: Configure Frontend Environment Variables (VAPI)

1. Navigate to the frontend directory:

   ```bash
   cd ../voice-agent-fe
   ```

2. Create `.env.local` file:
   ```bash
   # VAPI Configuration (from Step 2a)
   NEXT_PUBLIC_VAPI_PUBLIC_KEY=your_vapi_public_key
   NEXT_PUBLIC_VAPI_ASSISTANT_ID=your_vapi_assistant_id
   ```

#### ☐ Step 4: Install Dependencies and Run Migrations

**Backend Setup:**

```bash
# Navigate to backend directory
cd voice-agent-backend

# Install dependencies
uv pip install -r requirements.txt

# Apply all migrations to YOUR database
alembic upgrade head

# Create the vector search function
python -c "
import os
from dotenv import load_dotenv
load_dotenv()
import psycopg2

with open('migrations/create_match_documents_function.sql', 'r') as f:
    sql = f.read()

conn = psycopg2.connect(os.getenv('SUPABASE_DB_URI'))
cur = conn.cursor()
cur.execute(sql)
conn.commit()
cur.close()
conn.close()
print('✅ match_documents function created successfully')
"
```

**Frontend Setup:**

```bash
# Navigate to frontend directory
cd ../voice-agent-fe

# Install dependencies
npm install
```

#### ☐ Step 5: Verify Backend Setup

````bash
# From backend directory (voice-agent-backend)

# Check if migrations were applied
alembic current

# Verify the documents and leads tables exist
python -c "
import os
from dotenv import load_dotenv
load_dotenv()
import psycopg2

conn = psycopg2.connect(os.getenv('SUPABASE_DB_URI'))
cur = conn.cursor()

# Check documents table
cur.execute(\"SELECT column_name FROM information_schema.columns WHERE table_name='documents'\")
doc_columns = [row[0] for row in cur.fetchall()]
print(f'✅ Documents table columns: {doc_columns}')

# Check leads tableBoth Applications

**Terminal 1 - Start Backend (FastAPI):**

```bash
# From voice-agent-backend directory
uv run uvicorn main:app --reload --host 0.0.0.0 --port 8000

# The API will be available at:
# - http://localhost:8000
# - API Documentation: http://localhost:8000/docs
# - Alternative Docs: http://localhost:8000/redoc
````

**Terminal 2 - Start Frontend (Next.js):**

```bash
# From voice-agent-fe directory
npm run dev

# The frontend will be available at:
# - http://localhost:3000
```

**Testing the Voice Agent:**

1. Open http://localhost:3000 in your browser
2. Click on the floating voice widget (bottom-right corner)
3. Allow microphone permissions when prompted
4. Click the call button to start a voice conversation
5. The agent will use the backend API endpoints for knowledge retrieval

#### ☐ Step 6: Start the Application

```bash
# Run the application
uv run uvicorn main:app --reload

# The API will be available at http://localhost:8000
# Documentation at http://localhost:8000/docs
```

### 🔒 Security Notes

- **Never commit `.env`** to Git (already in `.gitignore`)
- **Never share your API keys** publicly
- **Use environment variables** for all sensitive data
- **Rotate keys regularly** for production deployments

### 🆘 Need Help?

If you encounter issues during setup:

1. Check the [Troubleshooting](#troubleshooting) section below
2. Verify all environment variables are set correctly
3. Ensure your Supabase project is active
4. Check that migrations ran successfully

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-org/prospectpulse-ai.git
cd voice-agent-backend

```

### 2. Install uv (if not already installed)

```bash
# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Alternative: Using pip
pip install uv

# Please explore official documentation for more details
```

### 3. Create Virtual Environment and Install Dependencies

```bash
# uv will automatically create a virtual environment and install dependencies
uv sync

# Or explicitly create environment and install
uv venv
source .venv/bin/activate  # On macOS/Linux
# On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -r requirements.txt
```

### 4. Environment Configuration

Create a `.env` file in the root directory with the following variables:

```bash
# Supabase Configuration
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_anon_key
SUPABASE_SERVICE_KEY=your_supabase_service_key

# Database Connection (for migrations - use Session Pooler connection string)
SUPABASE_DB_URI=postgresql://postgres.[project-ref]:[password]@aws-0-[region].pooler.supabase.com:6543/postgres

# AI Service Configuration
OPENAI_API_KEY=your_openai_api_key

# File Upload Configuration
ALLOWED_FILE_TYPES=pdf

# Optional: Model Configuration
DEFAULT_MODEL=gpt-4o-mini
```

### 5. Database Setup and Extensions

The following PostgreSQL extensions are required and will be enabled during migration:

```sql
-- Enable required extensions (handled by migrations)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";
```

### 6. Database Migrations with Alembic

The project uses Alembic for database schema management. Follow these steps:

#### Initial Setup (First Time Only)

```bash
# Initialize Alembic (already done, skip this step)
# alembic init migrations

# Configure alembic.ini with your database connection
# Update the sqlalchemy.url with your Supabase Session Pooler connection string
# sqlalchemy.url = postgresql://postgres.[project-ref]:[password]@aws-0-[region].pooler.supabase.com:6543/postgres
```

#### Apply Existing Migrations

```bash
# If starting fresh, run all migrations
alembic upgrade head

# If tables already exist in your database, stamp it with the current version
alembic stamp head
```

#### Create New Migrations (For Development)

```bash
# Generate a new migration after modifying SQLModel models
alembic revision --autogenerate -m "description of changes"

# Review the generated migration file in migrations/versions/
# Then apply it
alembic upgrade head
```

#### Current Database Schema

The application uses a single `documents` table:

```sql
CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    filename VARCHAR,
    storage_path VARCHAR,
    content VARCHAR,
    metadata JSON,
    embedding VECTOR(1536),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### Vector Search Function

A custom PostgreSQL function `match_documents` is created for accurate vector similarity search:

```bash
# Apply the match_documents function
psql $SUPABASE_DB_URI < migrations/create_match_documents_function.sql

# Or run via Python
python -c "
import os
from dotenv import load_dotenv
load_dotenv()
import psycopg2

with open('migrations/create_match_documents_function.sql', 'r') as f:
    sql = f.read()

conn = psycopg2.connect(os.getenv('SUPABASE_DB_URI'))
cur = conn.cursor()
cur.execute(sql)
conn.commit()
cur.close()
conn.close()
print('✅ match_documents function created')
"
```

## Project Structure

### Complete System Structure

```text
voice-agent-sdr/
├── voice-agent-backend/                   # Backend (FastAPI)
│   ├── app/
│   │   ├── __init__.py
│   │   ├── lifespan.py                # FastAPI lifespan for checkpointer
│   │   ├── vectorstore.py             # Vectorstore base operations
│   │   ├── api/                       # API endpoints
│   │   │   ├── __init__.py
│   │   │   ├── queries.py             # Query and streaming endpoints
│   │   │   ├── documents.py           # Document upload/management
│   │   │   ├── retrievals.py          # Voice-optimized retrieval
│   │   │   ├── leads.py               # Lead capture endpoint
│   │   │   └── prompts.py             # Custom prompt management
│   │   ├── core/                      # Core configuration
│   │   │   ├── __init__.py
│   │   │   └── config.py              # Supabase, embeddings, settings
│   │   ├── models/                    # Data models
│   │   │   ├── __init__.py
│   │   │   └── schemas.py             # Pydantic request/response schemas
│   │   ├── services/                  # Business logic layer
│   │   │   ├── __init__.py
│   │   │   ├── llm_service.py         # LangGraph workflow builder
│   │   │   ├── vectorstore_service.py # Document chunking, embedding
│   │   │   ├── tools_service.py       # Tool definitions (retriever, search, linkedin)
│   │   │   ├── reranked_service.py    # Cross-encoder reranking
│   │   │   ├── linkedin_service.py    # LinkedIn data scraping
│   │   │   ├── data_loader_service.py # Document loading utilities
│   │   │   └── partial_store.py       # In-memory partial response storage
│   │   └── utils/                     # Utility functions
│   │       ├── __init__.py
│   │       └── helpers.py             # System prompts, cost calculation
│   ├── migrations/                    # Alembic migrations
│   │   ├── versions/
│   │   │   ├── 9258dd7ccc15_create_documents_table.py
│   │   │   └── 2af1e9eff6a1_create_leads_table.py
│   │   ├── env.py                     # Alembic environment
│   │   └── create_match_documents_function.sql
│   ├── notebooks/                     # Jupyter experimentation
│   │   ├── advance-RAG.ipynb
│   │   └── customize_gpt.ipynb
│   ├── .env                           # Backend environment (not in git)
│   ├── .env.example                   # Backend environment template
│   ├── alembic.ini                    # Alembic configuration
│   ├── main.py                        # FastAPI entry point
│   ├── pyproject.toml                 # Python project metadata
│   ├── requirements.txt               # Python dependencies
│   ├── SystemArchitecture.md          # Detailed architecture doc
│   └── README.md                      # This file
│
└── voice-agent-fe/                # Frontend (Next.js + VAPI)
    ├── src/
    │   ├── app/                       # Next.js app directory
    │   │   ├── globals.css            # Global styles
    │   │   ├── layout.tsx             # Root layout
    │   │   ├── page.tsx               # Home page
    │   │   ├── about/
    │   │   ├── api-reference/
    │   │   ├── contact/
    │   │   ├── documentation/
    │   │   ├── privacy/
    │   │   ├── support/
    │   │   └── terms/
    │   └── components/
    │       ├── Footer.tsx             # Site footer
    │       ├── Header.tsx             # Site header
    │       └── VoiceAgent.tsx         # VAPI voice widget ⭐
    ├── .env.local                     # Frontend environment (not in git)
    ├── next.config.ts                 # Next.js configuration
    ├── package.json                   # Node dependencies
    ├── tailwind.config.ts             # Tailwind configuration
    ├── tsconfig.json                  # TypeScript configuration
    ├── USAGE.md                       # Voice widget integration guide
    └── README.md                      # Frontend documentation
```

## API Endpoints

All endpoints are designed to work seamlessly with ProspectPulse AI voice agents, providing concise, voice-friendly responses.

### Query Endpoints

#### POST `/query`

Execute a query against the knowledge base with AI agent response. Optimized for voice agent consumption.

**Request Body:**

```json
{
  "query": "What SEO services does the company offer?",
  "model": "gpt-4o-mini"
}
```

**Response:**

```json
{
  "response": "the company offers comprehensive SEO services including technical SEO audits, keyword research and optimization, on-page SEO, link building strategies, and content optimization...",
  "sources": [
    {
      "source": "services.pdf",
      "content": "relevant excerpt...",
      "rerank_score": 0.95
    }
  ],
  "message_id": "lc_run--uuid"
}
```

#### POST `/query/stream`

Streaming version of the query endpoint for real-time token generation. Perfect for voice agents requiring low-latency responses.

**Request Body:** Same as `/query`

**Response:** Server-Sent Events (SSE)

```
data: {"type": "content", "data": "the company offers"}
data: {"type": "content", "data": " comprehensive SEO"}
data: {"type": "done", "message_id": "uuid", "sources": [...]}
```

### Document Management

#### POST `/upload_document`

Upload one or multiple PDF documents for processing and embedding into the knowledge base.

**Request:**

- Content-Type: `multipart/form-data`
- Field: `file` (single file or list of files)

**Response:**

```json
{
  "message": "Documents uploaded and processed successfully",
  "files": ["case-study-healthcare.pdf", "services-overview.pdf"]
}
```

**Processing Steps:**

1. Extract text from PDF
2. Clean and preprocess text
3. Split into chunks (200 chars, 50 overlap)
4. Generate OpenAI embeddings (1536 dimensions)
5. Store in Supabase with pgvector

#### POST `/upload_from_websites`

Scrape and process content from websites into the knowledge base.

**Request Body:**

```json
{
  "urls": [
    "https://example.com/services/",
    "https://example.com/case-studies/"
  ]
}
```

**Response:**

```json
{
  "message": "Website content uploaded successfully",
  "urls_processed": 2
}
```

### Voice-Optimized Endpoints

#### POST `/retrieve`

Direct document retrieval endpoint optimized for voice agents. Returns concise, voice-friendly responses without conversational overhead.

**Request Body:**

```json
{
  "query": "healthcare case studies"
}
```

**Response:**

```json
{
  "success": true,
  "message": "Found 2 relevant documents about healthcare case studies...",
  "result": "Rerank Score: 0.953\nSource: healthcare-casestudy.pdf\nContent: AuraHealth achieved 150% increase in qualified leads...",
  "document_count": 2
}
```

**Use Case**: VAPI function calling can invoke this endpoint to retrieve knowledge without full conversational context.

#### POST `/leads`

Save lead information captured during voice conversations. Designed for VAPI function calling integration.

**Request Body:**

```json
{
  "name": "John Smith",
  "email": "john.smith@company.com"
}
```

**Response:**

```json
{
  "success": true,
  "message": "Lead saved successfully for John Smith",
  "lead_id": "uuid"
}
```

**Features:**

- Automatic deduplication by email
- Updates existing leads with new information
- Returns voice-friendly success messages

## Running the Application

### Development Mode with Auto-Reload

```bash
# Activate the virtual environment
source .venv/bin/activate  # On macOS/Linux
# On Windows: .venv\Scripts\activate

# Run with uvicorn
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Or use uv directly
uv run uvicorn main:app --reload
```

**Once running, access:**

- 📖 **API Documentation (Swagger)**: http://localhost:8000/docs
- 📋 **Alternative Docs (ReDoc)**: http://localhost:8000/redoc
- 🔍 **Health Check**: http://localhost:8000/

### Production Mode

```bash
# Run without auto-reload
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Docker (Optional)

```bash
# Build Docker image
docker build -t voice-agent .

# Run container
docker run -p 8000:8000 --env-file .env voice-agent
```

## Application Architecture

### System Overview

The application consists of two main components working together:

1. **Backend (FastAPI)**: Handles AI processing, document management, and provides API endpoints
2. **Frontend (Next.js + VAPI)**: Provides voice interface and user interaction

### ProspectPulse AI Integration

The voice functionality is powered by VAPI, which connects to the backend API:

```text
┌─────────────────────────────────────────────────────────────────┐
│                         User (Browser)                          │
│                    - Speaks to Voice Agent                      │
│                    - Microphone Input                           │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                     VAPI Platform                         │
│  - Speech-to-Text (STT)                                         │
│  - Natural Language Understanding                               │
│  - Function Calling (to Backend API)                            │
│  - Text-to-Speech (TTS)                                         │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   FastAPI Backend                               │
│  POST /query       - Conversational AI responses                │
│  POST /retrieve    - Knowledge base retrieval                   │
│  POST /leads       - Save lead information                      │
│  POST /upload_document - Add to knowledge base                  │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                Supabase (PostgreSQL + pgvector)                 │
│  - Documents with embeddings                                    │
│  - Leads table                                                  │
│  - Conversation checkpoints                                     │
└─────────────────────────────────────────────────────────────────┘
```

### Document Processing Flow

1. **Upload**: PDF files or website URLs uploaded via `/upload_document` or `/upload_from_websites`
2. **Text Extraction**: Extract text using LangChain document loaders
3. **Chunking**: Split text into 200-character chunks with 50-character overlap
4. **Embedding**: Generate 1536-dimensional vectors using OpenAI embeddings
5. **Storage**: Store in PostgreSQL with pgvector extension

### Voice Conversation Flow

1. **User Speaks**: User activates voice widget and speaks a query
2. **VAPI Processing**:
   - VAPI converts speech to text (STT)
   - Determines intent and required actions
   - Calls backend API endpoints as needed
3. **Backend Processing**:
   - Receives query via `/query` or `/retrieve` endpoint
   - Generates query embedding
   - Executes vector search with `match_documents` function
   - Applies cross-encoder reranking to top results
   - LangGraph executes retrieval and optional web search tools
   - LLM generates contextual response
4. **VAPI Response**:
   - Receives text response from backend
   - Converts to speech (TTS)
   - Streams audio to user
5. **UI Updates**: Frontend displays live transcription and conversation history

### Query Processing Flow (Backend)

1. **Query Received**: User query via `/query`, `/query/stream`, or `/retrieve`
2. **Embedding**: Generate query embedding using OpenAI
3. **Vector Search**: Call `match_documents` PostgreSQL function for similarity search
4. **Reranking**: Apply cross-encoder (ms-marco-MiniLM-L-6-v2) to top 3 results
5. **Tool Execution**: LangGraph agent executes:
   - `retrieve_documents`: Semantic search in knowledge base
   - `DuckDuckGoSearchRun`: Web search for current information
   - `linkedin_tool`: LinkedIn profile scraping (if needed)
6. **Response Generation**: LLM (GPT-4o/GPT-4o-mini) generates final response
7. **Persistence**: Save conversation to AsyncPostgresSaver checkpointer
8. **Streaming** (if `/query/stream`): Stream tokens in real-time with partial recovery

### Lead Capture Flow

1. **Voice Interaction**: VAPI agent asks for contact information during conversation
2. **Function Call**: VAPI calls `/leads` endpoint with captured data
3. **Deduplication**: Backend checks for existing email
4. **Storage**: Save or update lead in PostgreSQL `leads` table
5. **Confirmation**: Voice-friendly success message returned to VAPI

### Conversation Management

- **LangGraph Checkpointer**: Uses `AsyncPostgresSaver` for conversation state persistence
- **Thread-based**: Each conversation has a unique `thread_id`
- **Partial Recovery**: Streaming responses are saved incrementally for recovery on disconnect
- **Cross-Session**: Conversation history maintained across sessions

## VAPI Voice Agent Configuration

### Setting Up the VAPI Assistant

1. **Create Assistant** in [VAPI Dashboard](https://dashboard.vapi.ai):
   - **Voice Model**: Choose from OpenAI, ElevenLabs, or other providers
   - **Voice**: Select appropriate voice for SDR persona
   - **Model**: GPT-4o recommended for better understanding

2. **Configure System Prompt** (Example for SDR):

   ```
   You are an intelligent SDR assistant for the company. Your role is to:
   - Answer questions about our services, case studies, and capabilities
   - Qualify leads by understanding their needs and challenges
   - Capture contact information when appropriate
   - Provide concise, professional, and helpful responses

   Use the available functions to:
   - Retrieve information from the knowledge base
   - Save lead information when provided

   Be conversational, friendly, and professional. Keep responses concise
   for voice delivery.
   ```

3. **Configure Function Calling**:

   **Function: retrieve_knowledge**

   ```json
   {
     "name": "retrieve_knowledge",
     "description": "Retrieve relevant information from the knowledge base",
     "parameters": {
       "type": "object",
       "properties": {
         "query": {
           "type": "string",
           "description": "The search query to find relevant information"
         }
       },
       "required": ["query"]
     },
     "url": "https://your-backend-url.com/retrieve",
     "method": "POST"
   }
   ```

   **Function: save_lead**

   ```json
   {
     "name": "save_lead",
     "description": "Save lead contact information",
     "parameters": {
       "type": "object",
       "properties": {
         "name": {
           "type": "string",
           "description": "Lead's full name"
         },
         "email": {
           "type": "string",
           "description": "Lead's email address"
         }
       },
       "required": ["name", "email"]
     },
     "url": "https://your-backend-url.com/leads",
     "method": "POST"
   }
   ```

4. **Advanced Settings**:
   - **End Call Behavior**: Configure how the call ends
   - **Silence Detection**: Adjust sensitivity for better UX
   - **Interruption Handling**: Allow users to interrupt the agent
   - **Max Duration**: Set maximum call length

### Voice Widget Features

The [VoiceAgent.tsx](../voice-agent-fe/src/components/VoiceAgent.tsx) component provides:

- **Draggable Widget**: Repositionable floating button
- **Visual States**: Different animations for:
  - Idle (ready to start)
  - User speaking (blue pulsing orb)
  - Agent speaking (purple pulsing orb)
  - Listening (waiting for user input)
- **Live Transcription**: Real-time display of conversation
- **Volume Visualization**: Dynamic visual feedback during speech
- **Conversation History**: Scrollable chat interface
- **Responsive Design**: Works on desktop and mobile

### Embedding the Voice Widget

See [USAGE.md](../voice-agent-fe/USAGE.md) for detailed integration instructions:

- **React/Next.js**: Direct component import
- **Any Website**: IFrame or JavaScript embed options
- **Customization**: Tailwind CSS for styling

## Database Schema

### Documents Table

```sql
CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    filename VARCHAR,              -- Original filename
    storage_path VARCHAR,          -- Storage path reference
    content VARCHAR,               -- Full extracted text
    metadata JSON,                 -- Document metadata (source, page, etc.)
    embedding VECTOR(1536),        -- OpenAI embedding vector
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for vector similarity search (IVFFlat algorithm)
CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);
```

### Leads Table

```sql
CREATE TABLE leads (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR NOT NULL,         -- Lead's full name
    email VARCHAR UNIQUE NOT NULL, -- Lead's email (unique constraint)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for email lookups
CREATE INDEX ON leads (email);
```

**Features**:

- Email uniqueness enforced at database level
- Automatic deduplication using `ON CONFLICT` clause
- Timestamps for tracking when leads were captured/updated

### Vector Search Function

```sql
CREATE FUNCTION match_documents(
  query_embedding vector(1536),
  match_count int DEFAULT 3,
  filter jsonb DEFAULT '{}'::jsonb
) RETURNS TABLE (
  id uuid,
  filename character varying,
  storage_path character varying,
  content character varying,
  metadata jsonb,
  embedding vector(1536),
  created_at timestamp without time zone,
  similarity float
);
```

## Configuration

### Backend Environment Variables (.env)

| Variable               | Description                                   | Required |
| ---------------------- | --------------------------------------------- | -------- |
| `SUPABASE_URL`         | Supabase project URL                          | Yes      |
| `SUPABASE_API_KEY`     | Supabase anon key                             | Yes      |
| `SUPABASE_SERVICE_KEY` | Supabase service role key                     | Yes      |
| `SUPABASE_DB_URI`      | PostgreSQL connection string (Session Pooler) | Yes      |
| `OPENAI_API_KEY`       | OpenAI API key for embeddings and LLM         | Yes      |
| `RAPIDAPI_KEY`         | RapidAPI key for LinkedIn scraping            | Optional |
| `RAPIDAPI_HOST`        | RapidAPI host for LinkedIn API                | Optional |
| `ALLOWED_FILE_TYPES`   | Allowed file types for upload (default: pdf)  | No       |
| `DEFAULT_MODEL`        | Default LLM model (default: gpt-4o-mini)      | No       |

### Frontend Environment Variables (.env.local)

| Variable                        | Description                                | Required |
| ------------------------------- | ------------------------------------------ | -------- |
| `NEXT_PUBLIC_VAPI_PUBLIC_KEY`   | VAPI public key for voice functionality    | Yes      |
| `NEXT_PUBLIC_VAPI_ASSISTANT_ID` | VAPI assistant ID for the configured agent | Yes      |

**Note**: Frontend variables must be prefixed with `NEXT_PUBLIC_` to be accessible in the browser.

## Troubleshooting

### Backend Issues

**Issue**: Migration fails with "relation already exists"

```bash
# Solution: Stamp the database with current version
alembic stamp head
```

**Issue**: AsyncPostgresSaver error about synchronous calls

```bash
# Solution: Use async methods (await graph.ainvoke() instead of graph.invoke())
```

**Issue**: No results from vector search

```bash
# Solution: Ensure match_documents function is created
psql $SUPABASE_DB_URI < migrations/create_match_documents_function.sql
```

**Issue**: Import errors for langchain_community

```bash
# Solution: Reinstall dependencies
uv pip install -r requirements.txt
```

**Issue**: LinkedIn scraping not working

```bash
# Solution: Verify RapidAPI credentials are set correctly
# Check that RAPIDAPI_KEY and RAPIDAPI_HOST are in .env file
# Ensure you have an active subscription to the LinkedIn API on RapidAPI
```

### Frontend Issues

**Issue**: "VAPI_PUBLIC_KEY is not set" error

```bash
# Solution: Ensure .env.local exists in voice-agent-fe/ directory
# Verify variables are prefixed with NEXT_PUBLIC_
# Restart the dev server after adding environment variables
```

**Issue**: Microphone not working

```
Solution:
1. Ensure the site is served over HTTPS (required for microphone access)
2. Check browser permissions for microphone access
3. In development, localhost is allowed without HTTPS
4. Try a different browser if issues persist
```

**Issue**: Voice agent not connecting

```
Solution:
1. Verify VAPI Assistant ID is correct in .env.local
2. Check VAPI dashboard for assistant status
3. Ensure backend API is running and accessible
4. Check browser console for specific error messages
```

**Issue**: Function calling not working from VAPI

```
Solution:
1. Verify function configuration in VAPI dashboard matches backend endpoints
2. Ensure backend URL is publicly accessible (not localhost for production)
3. Check backend logs for incoming requests
4. Verify function parameters match the schema
```

### VAPI Configuration Issues

**Issue**: Agent responses are too verbose for voice

```
Solution:
1. Update system prompt to emphasize concise responses
2. Add instructions like "Keep responses under 2-3 sentences"
3. Use the /retrieve endpoint instead of /query for factual lookups
```

**Issue**: Agent not using knowledge base

```
Solution:
1. Ensure retrieve_knowledge function is configured in VAPI
2. Add explicit instructions in system prompt to use the function
3. Test the /retrieve endpoint directly to ensure it works
4. Check that documents are uploaded and embedded in the database
```

## Development

### Backend Development

#### Adding New Endpoints

1. Create route handler in `app/api/`
2. Import and register in `main.py`
3. Add request/response schemas in `app/models/schemas.py`

Example:

```python
# app/api/my_endpoint.py
from app.models.schemas import MyRequest

async def my_handler(request: MyRequest):
    return {"result": "success"}

# main.py
@app.post("/my_endpoint")
async def my_endpoint(request: MyRequest):
    from app.api.my_endpoint import my_handler
    return await my_handler(request)
```

#### Modifying Database Schema

1. Update SQLModel in `app/models/__init__.py`
2. Generate migration: `alembic revision --autogenerate -m "description"`
3. Review migration file in `migrations/versions/`
4. Apply migration: `alembic upgrade head`

#### Testing Backend Locally

```bash
# Test document upload
curl -X POST http://localhost:8000/upload_document \
  -F "file=@path/to/document.pdf"

# Test query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What services does the company offer?", "model": "gpt-4o-mini"}'

# Test retrieval (voice-optimized)
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "healthcare case studies"}'

# Test lead capture
curl -X POST http://localhost:8000/leads \
  -H "Content-Type: application/json" \
  -d '{"name": "John Doe", "email": "john@example.com"}'
```

### Frontend Development

#### Customizing the Voice Widget

The voice widget can be customized in `src/components/VoiceAgent.tsx`:

- **Colors**: Modify Tailwind classes for different states
- **Position**: Adjust initial position in `useEffect`
- **Behavior**: Configure VAPI event handlers
- **UI Elements**: Customize orb animations, transcription display

#### Adding New Pages

```bash
# Create new page
mkdir src/app/my-page
touch src/app/my-page/page.tsx

# Add navigation in Header.tsx
```

#### Testing Frontend Locally

```bash
# Development server with hot reload
npm run dev

# Build for production
npm run build

# Start production server
npm start

# Type checking
npm run type-check

# Linting
npm run lint
```

### Testing Voice Agent Integration

1. **Start Both Services**:

   ```bash
   # Terminal 1: Backend
   cd voice-agent-backend
   uv run uvicorn main:app --reload

   # Terminal 2: Frontend
   cd voice-agent-fe
   npm run dev
   ```

2. **Test Voice Interaction**:
   - Open http://localhost:3000
   - Click the voice widget
   - Allow microphone permissions
   - Start a conversation
   - Check browser console for VAPI events
   - Monitor backend logs for API calls

3. **Test Function Calling**:
   - Ask: "What services does the company offer?"
   - Should trigger `/retrieve` endpoint
   - Check backend logs for retrieval call
   - Verify response is returned to VAPI

4. **Test Lead Capture**:
   - Say: "My name is John Doe and my email is john@example.com"
   - Should trigger `/leads` endpoint
   - Check database for new lead entry
   - Verify confirmation message from agent

## Deployment

### Backend Deployment (FastAPI)

#### Option 1: Traditional VPS/Cloud

```bash
# Install dependencies
uv pip install -r requirements.txt

# Run with production settings
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4

# Or use gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

#### Option 2: Docker

```dockerfile
FROM python:3.13-slim

WORKDIR /app

# Install uv
RUN pip install uv

# Copy dependencies
COPY requirements.txt .
RUN uv pip install --system -r requirements.txt

# Copy application
COPY . .

# Run migrations
RUN alembic upgrade head

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# Build and run
docker build -t voice-agent-backend .
docker run -p 8000:8000 --env-file .env voice-agent-backend
```

#### Environment Considerations

- Set `ALLOWED_ORIGINS` for CORS in production
- Use HTTPS for all API endpoints
- Configure rate limiting for API protection
- Set up monitoring and logging (Sentry, DataDog, etc.)
- Use environment-specific `.env` files

### Frontend Deployment (Next.js)

#### Option 1: Vercel (Recommended)

```bash
# Install Vercel CLI
npm i -g vercel

# Deploy
vercel

# Set environment variables in Vercel dashboard:
# - NEXT_PUBLIC_VAPI_PUBLIC_KEY
# - NEXT_PUBLIC_VAPI_ASSISTANT_ID
```

#### Option 2: Docker

```dockerfile
FROM node:18-alpine AS deps
WORKDIR /app
COPY package*.json ./
RUN npm ci

FROM node:18-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
RUN npm run build

FROM node:18-alpine AS runner
WORKDIR /app
ENV NODE_ENV production
COPY --from=builder /app/next.config.ts ./
COPY --from=builder /app/public ./public
COPY --from=builder /app/.next ./.next
COPY --from=builder /app/node_modules ./node_modules
COPY --from=builder /app/package.json ./package.json

EXPOSE 3000
CMD ["npm", "start"]
```

#### Option 3: Static Export

```bash
# Add to next.config.ts
output: 'export'

# Build
npm run build

# Deploy the 'out' directory to any static host
```

### VAPI Production Configuration

1. **Update Function URLs**: Change localhost URLs to production endpoints

   ```json
   {
     "url": "https://api.yourdomain.com/retrieve",
     "method": "POST"
   }
   ```

2. **Enable HTTPS**: Required for microphone access
   - Use SSL certificate
   - Configure CORS properly
   - Use secure WebSocket connections

3. **Rate Limiting**: Protect backend APIs

   ```python
   from slowapi import Limiter
   limiter = Limiter(key_func=get_remote_address)

   @app.post("/retrieve")
   @limiter.limit("10/minute")
   async def retrieve(request: RetrievalRequest):
       # Your code
   ```

4. **Monitoring**:
   - Track VAPI call duration and costs
   - Monitor backend API response times
   - Set up alerts for errors
   - Log all function calls for debugging

5. **Optimization**:
   - Cache frequent queries
   - Use faster embedding models for retrieval
   - Optimize database indexes
   - Implement connection pooling

### Security Best Practices

1. **API Keys**: Never expose keys in client-side code
2. **CORS**: Whitelist only trusted origins
3. **Authentication**: Add API authentication for production
4. **Rate Limiting**: Prevent abuse
5. **Input Validation**: Sanitize all user inputs
6. **Database**: Use prepared statements, avoid SQL injection
7. **HTTPS**: Enforce HTTPS for all communications
8. **Environment Variables**: Never commit secrets to Git

## Performance Optimization

### Backend Optimizations

- **Vector Search**: Use appropriate `lists` parameter for IVFFlat index (typically sqrt of row count)
- **Reranking**: Limit to top 2-3 results for voice responses to reduce latency
- **Caching**: Cache frequent queries using Redis or in-memory storage
- **Connection Pooling**: Configure Supabase connection pooling properly
- **Async Operations**: Use async/await throughout for better concurrency
- **Batch Processing**: Process multiple document uploads in parallel

### Frontend Optimizations

- **Code Splitting**: Next.js automatic code splitting reduces initial load
- **Image Optimization**: Use Next.js Image component for optimized images
- **Lazy Loading**: Load voice widget components only when needed
- **Bundle Size**: Minimize dependencies and use tree-shaking
- **Caching**: Implement service workers for offline capability

### Voice Agent Optimizations

- **Concise Responses**: Train LLM to provide shorter, voice-friendly answers
- **Fast Retrieval**: Use `/retrieve` endpoint for quick knowledge lookups
- **Streaming**: Enable streaming responses for perceived performance
- **Preload**: Cache common queries and responses

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes with clear, descriptive commit messages
4. Test thoroughly (backend and frontend)
5. Update documentation as needed
6. Submit a pull request

### Development Guidelines

- **Python**: Follow PEP 8 style guide
- **TypeScript**: Use strict type checking
- **Comments**: Write clear comments for complex logic
- **Type Hints**: Add type hints to all Python functions
- **Testing**: Test API endpoints before committing
- **Documentation**: Update README for new features

## Resources

### Documentation

- **Backend**: [main.py](main.py), [SystemArchitecture.md](SystemArchitecture.md)
- **Frontend**: [voice-agent-fe/README.md](../voice-agent-fe/README.md), [USAGE.md](../voice-agent-fe/USAGE.md)
- **VAPI**: [docs.vapi.ai](https://docs.vapi.ai)
- **LangChain**: [python.langchain.com](https://python.langchain.com)
- **Supabase**: [supabase.com/docs](https://supabase.com/docs)

### Related Technologies

- **FastAPI**: [fastapi.tiangolo.com](https://fastapi.tiangolo.com)
- **Next.js**: [nextjs.org](https://nextjs.org)
- **pgvector**: [github.com/pgvector/pgvector](https://github.com/pgvector/pgvector)
- **LangGraph**: [langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph)
- **Tailwind CSS**: [tailwindcss.com](https://tailwindcss.com)

## License

This project is proprietary software.

## Support

For issues, questions, or contributions:

- 📧 **Email**: support@prospectpulse.ai
- 🐛 **Issues**: Open an issue in the repository
- 💬 **Discussions**: Use GitHub Discussions for questions
- 📚 **Documentation**: Check the docs folder for detailed guides

## Acknowledgments

Built with:

- 🚀 **FastAPI** - Modern Python web framework
- 🎙️ **VAPI** - Voice AI platform
- ⚡ **Next.js 15** - React framework with app router
- 🧠 **LangChain & LangGraph** - AI orchestration and agents
- 🗄️ **Supabase** - PostgreSQL with pgvector extension
- 🤖 **OpenAI** - Embeddings (text-embedding-ada-002) and LLM (GPT-4o)
- 🎨 **Tailwind CSS** - Utility-first CSS framework
- 🔍 **Cross-Encoder** - Result reranking for improved relevance

---

**Last Updated**: April 2026  
**Python Version**: 3.13  
**Node Version**: 18.17+  
**Framework**: FastAPI + Next.js with VAPI Voice Integration  
**Purpose**: AI-Powered SDR Voice Assistant with RAG capabilities
