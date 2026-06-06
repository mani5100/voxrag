# ProspectPulse AI SDR Assistant - System Architecture

This document describes the complete system architecture for ProspectPulse AI with RAG capabilities.

```text
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                         SYSTEM ARCHITECTURE DIAGRAM                                 │
│                  ProspectPulse AI SDR with RAG Backend                              │
└─────────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────────┐
│                           USER INTERACTION LAYER                                    │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌──────────────────────────────────────────────────────────────────────────────┐   │
│  │                          End User (Browser)                                  │   │
│  │                                                                              │   │
│  │   🎤 Speaks to Voice Agent                                                   │   │
│  │   👂 Listens to AI Responses                                                │   │
│  │   👁️  Views Live Transcription                                              │   │
│  │   📊 Sees Volume Visualization                                               │   │
│  └──────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
└───────────────────────────────┬─────────────────────────────────────────────────────┘
                                │
                                │ Voice/Audio Stream + WebRTC
                                ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              FRONTEND LAYER (Next.js 15)                            │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌──────────────────────────────────────────────────────────────────────────────┐   │
│  │                       VoiceAgent Component (React)                           │   │
│  │                        (@vapi-ai/web SDK Integration)                        │   │
│  │                                                                              │   │
│  │  ┌───────────────┐  BACKEND LAYER (FastAPI + Python 3.13)                        │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌──────────────────────────────────────────────────────────────────────────────┐   │
│  │                            API Endpoints                                     │   │
│  │                                                                              │   │
│  │  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  ┌───────────┐  │   │
│  │  │  POST /query   │  │POST /retrieve  │  │ POST /leads    │  │POST /upload│ │   │
│  │  │                │  │                │  │                │  │_document   │  │   │
│  │  │ - Full Conv AI │  │ - Quick Lookup │  │ - Save Lead    │  │            │  │   │
│  │  │ - Streaming    │  │ - Voice Opt.   │  │ - Dedupe Email │  │ - PDFs     │  │   │
│  │  │ - Sources      │  │ - Fast Return  │  │ - Confirmatio  │  │ - Websites │  │   │
│  │  └────────────────┘  └────────────────┘  └────────────────┘  └───────────┘  │   │
│  └──────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌──────────────────────────────────────────────────────────────────────────────┐   │
│  │                         Services Layer                                       │   │
│  │                                                                              │   │
│  │  ┌─────────────────────────────────────────────────────────────────────┐     │   │
│  │  │  LLM Service (llm_service.py)                                       │     │   │
│  │  │  • LangGraph workflow builder with ReAct agent                      │     │   │
│  │  │  • Tool binding and execution                                       │     │   │
│  │  │  • AsyncPostgresSaver for conversation checkpoints                  │     │   │
│  │  │  • Streaming token generation                                       │     │   │
│  │  └─────────────────────────────────────────────────────────────────────┘     │   │
│  │                                                                              │   │
│  │  ┌─────────────────────────────────────────────────────────────────────┐     │   │
│  │  │  Tools Service (tools_service.py)                                   │     │   │
│  │  │  • retrieve_documents: Vector similarity search + reranking         │     │   │
│  │  │  • DuckDuckGoSearchRun: Web search for current info                 │     │   │
│  │  │  • linkedin_tool: LinkedIn profile scraping via RapidAPI            │     │   │
│  │  └─────────────────────────────────────────────────────────────────────┘     │   │
│  │                                                                              │   │
│  │  ┌─────────────────────────────────────────────────────────────────────┐     │   │
│  │  │  VectorStore Service (vectorstore_service.py)                       │     │   │
│  │  │  • Document text extraction (PDFs, web pages)                       │     │   │
│  │  │  • Recursive text chunking (200 chars, 50 overlap)                  │     │   │
│  │  │  • OpenAI embedding generation (1536 dimensions)                    │     │   │
│  │  │  • Batch processing and storage                                     │     │   │
│  │  └─────────────────────────────────────────────────────────────────────┘     │   │
│  │                                                                              │   │
│  │  ┌─────────────────────────────────────────────────────────────────────┐     │   │
│  │  │  Reranking Service (reranked_service.py)                            │     │   │
│  │  │  • Cross-encoder: ms-marco-MiniLM-L-6-v2                            │     │   │
│  │  │  • Semantic similarity scoring                                      │     │   │
│  │  │  • Result reordering for relevance                                  │     │   │
│  │  └─────────────────────────────────────────────────────────────────────┘     │   │
│  │                                                                              │   │
│  │  ┌─────────────────────────────────────────────────────────────────────┐     │   │
│  │  │  LinkedIn Service (linkedin_service.py)                             │     │   │
│  │  │  • RapidAPI integration for profile scraping                        │     │   │
│  │  │  • Profile data extraction and formatting                           │     │   │
│  │  └─────────────────────────────────────────────────────────────────────┘     │   │
│  └──────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
│  ┌──────────────────────────────────────────────────────────────────────────────┐   │
│  │                      System Prompts (helpers.py)                             │   │
│  │                                                                              │   │
│  │  • EMAIL_SYSTEM_PROMPT: Email response strategy generation                   │   │
│  │  • LINKEDIN_SYSTEM_PROMPT: LinkedIn outreach strategy                        │   │
│  │  • DEFAULT_SYSTEM_PROMPT: General SDR assistant behavior                     │   │
│  └──────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
└───────────────────────────────┬─────────────────────────────────────────────────────┘
                                │
                                │ SQL Queries & Vectoronfiguration                            │   │
│  │                                                                              │   │
│  │  System Prompt: SDR Assistant for the company                            │   │
│  │  Voice Model: OpenAI / ElevenLabs / PlayHT                                   │   │
│  │  LLM Model: GPT-4o / GPT-4o-mini                                             │   │
│  │                                                                              │   │
│  │  ┌─────────────────────────────────────────────────────────────────────┐     │   │
│  │  │              Function Calling (Server Tools)                        │     │   │
│  │  │                                                                     │     │   │
│  │  │  1. retrieve_knowledge(query: str)                                  │     │   │
│  │  │     → POST /retrieve                                                │     │   │
│  │  │     → Returns: Knowledge base results                               │     │   │
│  │  │                                                                     │     │   │
│  │  │  2. save_lead(name: str, email: str)                                │     │   │
│  │  │     → POST /leads                                                   │     │   │
│  │  │     → Returns: Success confirmation                                 │     │   │
│  │  └─────────────────────────────────────────────────────────────────────┘     │   │
│  └──────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                     │
└───────────────────────────────┬─────────────────────────────────────────────────────┘
                                │
                                │ HTTPS API Calls (Function Calling)
                                ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                             BACKEND LAYER                                           │
├───────────────────────────────┬─────────────────────────────────────────────────────┤
│                                                                                     │
│   ┌─────────────────────────────────────────────────────────────────────────────┐   │
│   │                DATA LAYER (Supabase PostgreSQL + pgvector)                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌───────────────────────────────────────────────────────────────────────────────┐  │
│  │                            Core Database Tables                               │  │
│  │                                                                               │  │
│  │  ┌─────────────────────────────────────────────────────────────────────────┐  │  │
│  │  │  documents (Knowledge Base)                                             │  │  │
│  │  │  ────────────────────────────────────────────────────────────────────   │  │  │
│  │  │  • id (UUID, PK)                                                        │  │  │
│  │  │  • filename (VARCHAR) - Original file name                              │  │  │
│  │  │  • storage_path (VARCHAR) - Reference path                              │  │  │
│  │  │  • content (TEXT) - Full extracted text                                 │  │  │
│  │  │  • metadata (JSONB) - Source, page numbers, etc.                        │  │  │
│  │  │  • embedding (VECTOR(1536)) - OpenAI embedding                          │  │  │
│  │  │  • created_at (TIMESTAMP)                                               │  │  │
│  │  │                                                                         │  │  │
│  │  │  Indexes:                                                               │  │  │
│  │  │  • IVFFlat index on embedding for fast similarity search               │  │  │
│  │  └─────────────────────────────────────────────────────────────────────────┘  │  │
│  │                                                                               │  │
│  │  ┌─────────────────────────────────────────────────────────────────────────┐  │  │
│  │  │  leads (Contact Information)                                            │  │  │
│  │  │  ────────────────────────────────────────────────────────────────────   │  │  │
│  │  │  • id (UUID, PK)                                                        │  │  │
│  │  │  • name (VARCHAR, NOT NULL) - Lead's full name                          │  │  │
│  │  │  • email (VARCHAR, UNIQUE, NOT NULL) - Lead's email                     │  │  │
│  │  │  • created_at (TIMESTAMP) - First capture time                          │  │  │
│  │  │  • updated_at (TIMESTAMP) - Last update time                            │  │  │
│  │  │                                                                         │  │  │
│  │  │  Constraints:                                                           │  │  │
│  │  │  • UNIQUE constraint on email for automatic deduplication              │  │  │
│  │  │  • Index on email for fast lookups                                     │  │  │
│  │  └─────────────────────────────────────────────────────────────────────────┘  │  │
│  │                        EXTERNAL INTEGRATIONS                                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐  ┌────────────┐  │
│  │   OpenAI API     │  │   VAPI Platform  │  │   RapidAPI       │  │ DuckDuckGo │  │
│  │                  │  │                  │  │                  │  │   Search   │  │
│  │ • Embeddings     │  │ • Voice STT/TTS  │  │ • LinkedIn       │  │            │  │
│  │   (ada-002)      │  │ • Call Routing   │  │   Scraping       │  │ • Web      │  │
│  │ • LLM Models     │  │ • Function Call  │  │ • Profile Data   │  │   Search   │  │
│  │   (GPT-4o/mini)  │  │ • WebRTC         │  │ • Company Info   │  │ • Real-time│  │
│  │ • Token Usage    │  │ • Analytics      │  │                  │  │   Results  │  │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘  └────────────┘ │
│  │  └─────────────────────────────────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────────────────────────┘  │
│                                                                                     │
│  ┌───────────────────────────────────────────────────────────────────────────────┐  │
│  │                      Po   DETAILED FLOW DIAGRAMS                                 │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  1. Voice Conversation Flow (Main Use Case):                                        │
│     ────────────────────────────────────────────────────────────────────────────    │
│     User Speaks                                                                     │
│        ↓                                                                            │
│     VAPI (STT) → Text Transcription                                                 │
│        ↓                                                                            │
│     VAPI LLM → Intent Analysis & Function Call Decision                             │
│        ↓                                                                            │
│     [If needs knowledge] → POST /retrieve (FastAPI)                                 │
│        ↓                                                                            │
│     Vector Search → match_documents(embedding) → Top 3 Results                      │
│        ↓                                                                            │
│     Cross-Encoder Reranking → Top 2 Results                                         │
│        ↓                                                                            │
│     Return to VAPI with Knowledge Context                                           │
│        ↓                                                                            │
│     VAPI LLM → Generate Response with Context                                       │
│        ↓                                                                            │
│     VAPI (TTS) → Audio Response                                                     │
│        ↓

### 1. Frontend Layer (Next.js 15 + VAPI)

**Purpose**: Voice interface and user interaction

**Components**:
- VoiceAgent.tsx - Main voice widget with VAPI integration
- Live transcription display
- Conversation history viewer
- Volume visualization
- Draggable/repositionable widget

**Technologies**:
- Next.js 15 (App Router)
- TypeScript
- VAPI Web SDK (@vapi-ai/web)
- Tailwind CSS
- React hooks for state management

### 2. VAPI Platform Layer

**Purpose**: Voice AI orchestration and processing

**Capabilities**:
- Speech-to-Text (STT) - Convert user speech to text
- Text-to-Speech (TTS) - Convert AI responses to speech
- Function Calling - Invoke backend APIs as needed
- Call Management - Handle connection, interruptions, silence
- WebRTC - Real-time audio streaming

**Configuration**:
- Assistant ID with custom system prompt
- Voice model selection
- Function definitions pointing to backend endpoints

### 3. Backend Layer (FastAPI + Python)

**Purpose**: AI processing, RAG, and data management

**Main API Endpoints**:
- `/query` - Full conversational AI with LangGraph
- `/query/stream` - Streaming responses with SSE
- `/retrieve` - Quick knowledge base lookups (voice-optimized)
- `/leads` - Lead capture and storage
- `/upload_document` - PDF document processing
- `/upload_from_websites` - Web scraping to knowledge base

**Services Architecture**:
- **llm_service.py**: LangGraph workflow, ReAct agent, tool binding
- **tools_service.py**: Vector retrieval, web search, LinkedIn scraping
- **vectorstore_service.py**: Document processing, chunking, embedding
- **reranked_service.py**: Cross-encoder reranking for relevance
- **linkedin_service.py**: RapidAPI integration for LinkedIn data
- **partial_store.py**: In-memory storage for streaming recovery

### 4. Data Layer (Supabase PostgreSQL + pgvector)

**Database Tables**:

1. **documents** - Knowledge base with vector embeddings
   - Stores processed document chunks
   - 1536-dimensional OpenAI embeddings
   - IVFFlat index for fast similarity search

2. **leads** - Contact information from conversations
   - Name and email with UNIQUE constraint
   - Automatic deduplication
   - Timestamps for tracking

3. **checkpoints** - LangGraph conversation state
   - Persistent conversation memory
   - Thread-based organization
   - Enables multi-turn conversations

**PostgreSQL Extensions**:
- pgvector - Vector similarity search
- uuid-ossp - UUID generation
- pgcrypto - Cryptographic functions

**Custom Functions**:
- match_documents() - Optimized vector similarity search

### 5. External Integrations

**OpenAI**:
- Embeddings: text-embedding-ada-002 (1536D)
- LLM: GPT-4o, GPT-4o-mini
- Usage tracking and cost calculation

**VAPI**:
- Voice processing infrastructure
- STT/TTS models
- Function calling orchestration
- WebRTC connection management

**RapidAPI**:
- LinkedIn profile scraping
- Company information retrieval
- Professional data enrichment

**DuckDuckGo**:
- Web search for current information
- No API key required
- Fallback for non-KB queries

### 6. AI Agent Architecture (LangGraph)

**Workflow**:
1. ReAct agent pattern (Reasoning + Acting)
2. Tool selection based on query analysis
3. Parallel tool execution when possible
4. Result aggregation and synthesis
5. Conversation state persistence

**Available Tools**:
- retrieve_documents - Semantic search in knowledge base
- DuckDuckGoSearchRun - Web search
- linkedin_tool - LinkedIn profile scraping

**State Management**:
- AsyncPostgresSaver for checkpointing
- Thread-based conversation tracking
- Cross-session memory persistence

### 7. Vector Search Pipeline

**Processing Steps**:
1. Query embedding generation (OpenAI)
2. Cosine similarity search (pgvector)
3. Top 3 results retrieval
4. Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
5. Top 2 results selection
6. Context formatting for LLM

**Optimization**:
- IVFFlat indexing for speed
- Batch embedding generation
- Result caching (future enhancement)

### 8. Security & Performance

**Security**:
- Environment variables for all secrets
- HTTPS enforcement for production
- CORS configuration
- Input validation and sanitization
- Rate limiting (recommended for production)

**Performance**:
- Async/await throughout backend
- Connection pooling (Supabase)
- Streaming responses for perceived speed
- Efficient vector indexing
- Cross-encoder limited to top candidates

### 9. Development & Deployment

**Local Development**:
- Backend: `uv run uvicorn main:app --reload`
- Frontend: `npm run dev`
- Environment: `.env` and `.env.local` files

**Production Deployment**:
- Backend: Docker, VPS, or cloud platform
- Frontend: Vercel (recommended), Docker, or static export
- Database: Supabase hosted PostgreSQL
- VAPI: Cloud-hosted, configured via dashboard

### 10. Monitoring & Observability

**Recommended Tools**:
- Backend logs: FastAPI built-in logging
- VAPI analytics: Dashboard insights
- Database: Supabase monitoring
- Error tracking: Sentry (optional)
- Cost tracking: OpenAI usage dashboard

**Key Metrics**:
- VAPI call duration and costs
- Backend API response times
- Vector search latency
- LLM token usage
- Lead capture conversion rate                   │
│     Return Success to Admin                                                         │
│                                                                                     │
│  4. Full AI Query Flow (Conversational with Tools):                                 │
│     ────────────────────────────────────────────────────────────────────────────    │
│     User Query → POST /query {query, model}                                         │
│        ↓                                                                            │
│     LangGraph Workflow Initialized with Tools:                                      │
│        • retrieve_documents_tool                                                    │
│        • DuckDuckGoSearchRun                                                        │
│        • linkedin_tool                                                              │
│        ↓                                                                            │
│     ReAct Agent Loop:                                                               │
│        1. Analyze Query → Decide which tools to use                                 │
│        2. Execute Tools (retrieve_documents, web search, etc.)                      │
│        3. Aggregate Results                                                         │
│        4. Generate Final Response                                                   │
│        ↓                                                                            │
│     Save to AsyncPostgresSaver (checkpoints table)                                  │
│        ↓                                                                            │
│     Return {response, sources, message_id}                                          │
│        ↓                                                                            │
│     Client Displays Response                                                        │
│                                                                                     │
│  5. Web Scraping Flow (Website to Knowledge Base):                                  │
│     ────────────────────────────────────────────────────────────────────────────    │
│     POST /upload_from_websites {urls: [...]}                                        │
│        ↓                                                                            │
│     For Each URL:                                                                   │
│        → Fetch HTML Content                                                         │
│        → Extract Text (BeautifulSoup)                                               │
│        → Clean & Process                                                            │
│        → Chunk Text                                                                 │
│        → Generate Embeddings                                                        │
│        → Store in documents table                                                   │
│        ↓                                                                            │
│     Return {urls_processed, success}                                              ──┐
│                         DATA LAYER (Supabase PostgreSQL)                            │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌───────────────────────────────────────────────────────────────────────────────┐  │
│  │                               Database Tables                                 │  │
│  │                                                                               │  │
│  │  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐                 │  │
│  │  │   users      │      │ conversations│      │  prompts     │                 │  │
│  │  │              │      │              │      │              │                 │  │
│  │  │ - id         │      │ - id         │      │ - id         │                 │  │
│  │  │ - email      │      │ - user_id    │      │ - user_id    │                 │  │
│  │  │ - password   │      │ - messages   │      │ - content    │                 │  │
│  │  │ - role       │      │ - created_at │      │ - type       │                 │  │
│  │  │ - created_at │      │ - updated_at │      │ - created_at │                 │  │
│  │  │ - is_active  │      │              │      │              │                 │  │
│  │  └──────────────┘      └──────────────┘      └──────────────┘                 │  │
│  │                                                                               │  │
│  │  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐                 │  │
│  │  │  documents   │      │   KB_Aceess  │      | messages     |                 │  │
│  │  │              │      │              │      |  -id         |                 │  │
│  │  │ - id         │      │ - id         │      |  -conv_id    |                 │  │
│  │  │ - user_id    │      │ - user_id    │      |  -user_id    |                 │  │
│  │  │ - filename   │      │ - hasAccess  │      |  -role       |                 │  │
│  │  │ - file_path  │      │              │      |  -content    |                 │  │
│  │  │ - uploaded_at│      │ - timestamp  │      |              |                 │  │
│  │  │ - size       │      │              │      |              |                 │  │
│  │  │ - metadata   │      │              │      |              |                 │  │
│  │  └──────────────┘      └──────────────┘      └──────────────┘                 │  │
│  │                                                                               │  │
│  └───────────────────────────────────────────────────────────────────────────────┘  │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────────┐
│                        EXTERNAL INTEGRATIONS                                        │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌──────────────┐          ┌──────────────┐          ┌──────────────┐               │
│  │   AI/LLM     │          │ File Storage │          │ Authentication│              │
│  │   Service    │◄────────►│   Service    │◄────────►│   Service    │               │
│  │              │          │              │          │              │               │
│  │ - OpenAI     │          │ - Supabase   │          │ - Supabase   │               │
│  │              │          │   Storage    │          │   Auth       │               │
│  │              │          │              │          │ - Credential │               │
│  │              │          │              │          │    Auth      │               │
│  └──────────────┘          └──────────────┘          └──────────────┘               │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────────┐
│                           FLOW SUMMARY                                              │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  1. Authentication Flow:                                                            │
│     End User → Login Page → Supabase Auth → Dashboard (Role-based redirect)         │
│                                                                                     │
│  2. Admin User Management:                                                          │
│     Admin → User Management → Next.js API → Supabase DB → Update user permissions   │
│                                                                                     │
│  3. AI Chat Flow:                                                                   │
│     User → Query Input → FastAPI Backend → AI Service → Response → Display          │
│     Conversation History → Next.js API → Supabase DB                                │
│                                                                                     │
│  4. System Prompts:                                                                 │
│     User → Prompt CRUD → FastAPI Backend → Supabase DB → Updated List               │
│                                                                                     │
│  5. Knowledge Base:                                                                 │
│     User → Upload PDF → FastAPI Backend → File Storage + DB → Document List Update  │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘
```