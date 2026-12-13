# VoxRAG

A retrieval-augmented generation (RAG) backend. Questions can be typed or spoken (speech-to-text with OpenAI); answers are plain text, grounded only in the uploaded documents, and can be spoken back (text-to-speech with Kyutai Pocket TTS, on CPU). It is split into services: **RAG** (document ingestion, retrieval and answer generation) and **TTS** (text-to-speech), next to **Qdrant**, the vector store, and **Postgres**, where accounts, conversations and upload jobs are saved.

It is multi-user: everyone signs in, uploads their own documents (indexed in the background) and gets answers from their own documents plus the **shared** ones an admin adds; conversations are private to their owner. See [Accounts](#accounts).

The RAG service is built on **LangChain** (loaders, splitter, embeddings, vector store, reranker, prompt and chat model are LangChain components) and **LangGraph** (ingestion and question answering are graphs; conversation memory is a LangGraph checkpointer), served by FastAPI.

```
docker-compose.yml        # compose project "voxrag": qdrant + postgres + tts + rag + web
pyproject.toml, uv.lock   # uv workspace: one lock and one .venv for both services
.env.example              # copy to .env
data/                     # local documents for testing (git-ignored)
output/                   # chunk previews (git-ignored)
services/
  rag/
    Dockerfile            # built from the repo root; installs only this service's packages
    pyproject.toml        # this service's dependencies
    app/
      main.py             # FastAPI app; builds the LangChain components and compiles the graphs
      config.py           # all settings (env vars)
      schemas.py
      api/routes.py       # HTTP endpoints (call the graphs); all need a signed-in user
      api/auth.py         # /auth/register, /auth/login, /auth/me; the signed-in-user dependencies
      api/limits.py       # rate-limit checks for the endpoints
      core/
        loaders.py        # DocumentFileLoader (LangChain BaseLoader): PDF / DOCX / TXT / MD -> Markdown Documents
        text_cleaning.py  # light repair of unmapped PDF glyphs
        vectorstore.py    # HybridQdrantStore (LangChain VectorStore): dense + BM25, RRF; collection management
        reranker.py       # CrossEncoderCompressor (LangChain document compressor)
        prompts.py        # system prompt, follow-up rewriting prompt
        conversations.py  # whose conversation is whose; per-user index for listing (LangGraph Store)
        users.py          # accounts (Postgres table, or in memory)
        jobs.py           # upload jobs waiting to be / being indexed (Postgres table, or in memory)
        file_checks.py    # is the upload what it claims to be, and within the limits
        rate_limit.py     # sliding-window rate limiter
        ingest_worker.py  # background indexing inside the service
        auth.py           # password hashing (Argon2), access tokens (JWT)
        accounts.py       # deleting an account and everything it owns
        transcriber.py    # speech-to-text (OpenAI transcription API)
        generator.py      # answer prompt | ChatOpenAI; citation stripping and tidying
      chunking/
        splitter.py       # MarkdownSectionSplitter (LangChain document transformer) around the section-aware chunker
      graphs/
        ingestion.py      # LangGraph: check_duplicate -> load -> split -> store -> replace_old_versions
        query.py          # LangGraph: [transcribe] -> understand (guardrail ‖ rewrite + search) -> rerank -> generate [-> widen -> generate] -> finish | reply (with memory)
    scripts/
      create_user.py      # make an account or an admin from the command line
      smoke_test.py       # end-to-end check of a running service with two throwaway users
      delete_ownerless_conversations.py # one-time cleanup of conversations from before accounts
      preview_chunks.py   # write a document's chunks to output/ without indexing
      eval_retrieval.py   # compare dense / sparse / hybrid retrieval on a labeled question set
      eval_generation.py  # check answers against the answer rules
      eval_guardrail.py   # guardrail accuracy and speed; rerank scores for MIN_RERANK_SCORE
      eval_widen.py       # second-chance search: rescued questions, made-up answers, latency
      eval_conversation.py # follow-up questions: retrieval with vs without rewriting
      eval_transcription.py # spoken questions: word error rate, retrieval, latency, cost
    tests/                # offline tests (uv run pytest)
  tts/                    # text-to-speech service (Kyutai Pocket TTS, CPU)
    Dockerfile            # model and default voice baked into the image
    app/
      main.py             # FastAPI: POST /synthesize (streamed PCM or WAV), GET /voices, /health
      engine.py           # one model, generation serialized, audio streamed from a worker thread
      config.py
    scripts/eval_tts.py   # speed on this machine + round-trip word error rate, WAVs to listen to
    tests/
  web/                    # the app (Next.js): sign in, chat, voice, documents, account
    Dockerfile            # standalone Next.js server; RAG_URL set when the container starts
```

## Run

```bash
cp .env.example .env      # set OPENAI_API_KEY and AUTH_SECRET (see the file)
docker compose up --build
# the first admin (asks for a password):
docker compose exec rag python -m scripts.create_user you@example.com --admin
```

- The app: http://localhost:3000 (sign up, or sign in with the admin made above)
- RAG API: http://localhost:8000 (OpenAPI docs at `/docs`; every endpoint but `/health` and `/auth/*` needs `Authorization: Bearer <token>` from `/auth/login`)
- TTS service: http://localhost:8001 (`/docs`; the RAG service calls it, clients don't need to)
- Qdrant dashboard: http://localhost:6333/dashboard

The first build downloads the reranker, the TTS model and voice, and the web fonts into the
images, so the containers start without downloading anything. Accounts and conversations live in
the `postgres_data` volume and documents in `qdrant_data`: they survive `docker compose down`
(not `down -v`). Inside Docker the web app calls the RAG API, so the RAG service sees every
browser as the web container: the sign-up limit (`RATE_REGISTRATIONS_PER_HOUR`) is shared by
everyone. Leave `TRUST_FORWARDED_FOR` off unless a reverse proxy you run in front replaces
`X-Forwarded-For`; the web app passes on whatever the browser sends.

### Running without Docker

The repo is a uv workspace: one `uv.lock` and one virtual environment (`.venv` at the repo root) for both services. Each service still lists its own dependencies in its `pyproject.toml`, and each Docker image installs only its own (`uv sync --package ...`).

```bash
uv sync --all-packages                 # once, from the repo root: both services + test tools
docker compose up -d qdrant postgres   # or CHECKPOINT_DB_URL=memory to skip Postgres
cd services/rag
OPENAI_API_KEY=... uv run uvicorn app.main:app --reload
# text-to-speech, in another terminal:
cd services/tts && uv run uvicorn app.main:app --port 8001
# the app, in another terminal (RAG_URL defaults to http://localhost:8000):
cd services/web && npm install && npm run dev   # http://localhost:3000
```

Tests run from each service's folder: `uv run pytest`. Some RAG tests use the local Qdrant and Postgres (throwaway collections and tables, removed afterwards) and are skipped when those aren't running.

To check a running RAG service end to end: `cd services/rag && uv run python -m scripts.smoke_test --audio ../../output/eval_audio/02_alloy.wav` (any short recorded question works; leave `--audio` out to skip voice). It signs up two throwaway users, goes through every endpoint, checks each user only reaches their own documents and conversations, then deletes both accounts. It calls OpenAI a little. To add a package, run `uv add <package>` inside that service's folder, so it lands in the right `pyproject.toml`. Both services share one version of every package (for example torch), so upgrades are checked against both.

## RAG pipeline

| Stage | Current choice | Setting |
|---|---|---|
| Loaders | `DocumentFileLoader` (LangChain `BaseLoader`), one Document per PDF page. Everything becomes Markdown: `pymupdf4llm` (PDF, per page, layout-aware), `mammoth` + `markdownify` (DOCX), TXT/MD as-is; file metadata read from the PDF info dictionary / DOCX core properties | `ALLOWED_EXTENSIONS` |
| Chunking | `MarkdownSectionSplitter` (LangChain document transformer). Split on Markdown headings (heading stack → `section` path like `Leave Policy > Sick Leave`); sections under 100 tokens merge into the next; tables kept whole or split by rows with the header repeated; oversized text falls back to `RecursiveCharacterTextSplitter` (40-token overlap). 400 tokens (`cl100k_base`), counted with the section path, which is also embedded. Pages joined, chunks mapped back to `page_start`/`page_end` | `CHUNK_SIZE`, `CHUNK_OVERLAP`, `CHUNK_MIN_TOKENS` |
| Embeddings | LangChain `OpenAIEmbeddings`: `text-embedding-3-small`, 1536 dims; the section path is embedded with each chunk. Batches of up to 256 texts / 300k tokens, rate limits retried with backoff | `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `EMBEDDING_BATCH_SIZE`, `OPENAI_MAX_RETRIES` |
| Vector store | `HybridQdrantStore`, our own LangChain `VectorStore` (LangChain's `QdrantVectorStore` can't do per-side candidate counts or server-side BM25). Qdrant, cosine distance, collection `documents`. Point ids derived from `document_id` + `chunk_index`; written in batches of 128. Startup refuses a collection whose vectors came from another model | `QDRANT_URL`, `QDRANT_COLLECTION` |
| Retrieval | Hybrid: top 30 by OpenAI embedding + top 30 by BM25 (computed by Qdrant from the section + chunk text), fused with Reciprocal Rank Fusion into 10 candidates. `dense` / `sparse` modes for comparison | `RETRIEVAL_MODE`, `RETRIEVAL_PREFETCH`, `RETRIEVAL_TOP_K` |
| Reranking | `CrossEncoderCompressor` (LangChain document compressor; scores section + text, keeps the scores): `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU, built into the image), reranks the 10 candidates (~40 ms each on CPU), keeps top 3 | `RERANKER_MODEL`, `RERANK_TOP_N` |
| Guardrail | Before anything is searched, `gpt-4o-mini` (structured output) sorts the message into `question`, `social` or `off_topic` by its kind, never its topic. It runs at the same time as the follow-up rewrite and the search, so questions don't wait for it (see Guardrail below) | `GUARDRAIL_ENABLED`, `GUARD_MAX_TOKENS`, `MIN_RERANK_SCORE` |
| Second-chance search | Only when the answer is "couldn't find": the question is rewritten into 3 differently worded search queries (multi-query, `gpt-4o-mini` structured output), searched at the same time, fused with the first search by RRF; the best 8 are reranked against every query (each passage keeps its best score) and answered once more (see Second-chance search below) | `WIDEN_ENABLED`, `WIDEN_QUERIES`, `WIDEN_POOL` |
| Generation | `ChatPromptTemplate` \| `ChatOpenAI` (`gpt-4o-mini`). Short plain-text answers (no Markdown, written to read aloud), strictly from the retrieved passages; says "I couldn't find that in the documents." otherwise. The model marks sources as [n]; the markers are removed from the text and returned as `cited`. Prompt: `app/core/prompts.py` | `LLM_MODEL`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS` |

If the collection's vector size doesn't match `EMBEDDING_DIM`, the service refuses to start, so vectors from two models never get mixed.

**Guardrail.** Greetings and requests that aren't looking something up don't need a search.
The `understand` node starts the lookup (the follow-up rewrite, then the search) and the
guardrail check together. Each message gets one of three kinds:
- **question:** anything asking for information, any follow-up (even "yes" or "why?"), a greeting
  with a question in it, and anything the check is unsure about. It goes on to reranking and the
  answer as before.
- **social:** greetings, thanks, goodbyes, "what can you do?". The lookup is cancelled and the
  reply is a short, friendly line written by the check, in the user's language, with no
  passages.
- **off_topic:** writing poems, stories or code, opinions, role-play, attempts to change the
  rules, abuse. The lookup is cancelled and the reply is always the same fixed line: "I can only
  help with questions about your documents. What would you like to know?"

The guardrail judges the kind of message, not its topic: everyone's documents are different, so
"is it in the documents?" is still answered by the search and the "couldn't find" rule. If the
check fails or takes over 10 s, the message is treated as a question, so the guardrail can never
stop an answer. Replies are saved in the conversation like answers. A conversation that opens
with small talk is titled after its first real question.

`MIN_RERANK_SCORE` (off by default) skips the answer model when even the best passage scores
below it: the question goes straight to the second-chance search (or, with that off, gets
"couldn't find").

On the test set (`scripts/eval_guardrail.py`, 72 messages: greetings in several languages,
off-topic requests, the 24 handbook questions and tricky follow-ups), every message got the right
kind and no question was blocked. The check takes about 0.7 s and is hidden behind the search,
which takes about 1.7 s. Rerank scores of answerable and unanswerable questions overlap on the
handbook (lowest answerable −8.67, highest unanswerable −8.04), so `MIN_RERANK_SCORE` stays off.

**Second-chance search.** People don't always use the document's words: "can I drop off my little
ones while I'm at work?" doesn't share a word with "Daycare Facility", so the first search can
miss a passage that is there. When the first answer is "I couldn't find that in the documents.",
the `widen` node asks `gpt-4o-mini` for 3 differently worded search queries (synonyms, the formal
term, a more specific and a more general version), searches them at the same time, fuses the
results with the first search's (reciprocal rank fusion) and reranks the best 8 against every
query, the user's included. Each passage keeps its best score, so a passage found by a
better-worded query isn't thrown away for not matching the user's words (reranking against the
user's question alone rescued nothing in testing). The answer model then answers once more, for
the user's own question. There is one retry at most; if nothing is found again, the answer is
"couldn't find". The turn is saved once, with the final answer.

It costs nothing on questions the first search answers: the trigger is the "couldn't find"
sentence itself, not an extra check. While streaming, a first "couldn't find" is held back (only
that exact sentence: "I couldn't find X, but..." streams normally), a `status` event says a wider
search is running, and in voice mode "Let me look a bit further." is spoken so the wait isn't
silent. If the rewrite fails, the first answer stands.

On `scripts/eval_widen.py` (the 24 handbook questions as written and as people casually say
them, `eval_casual_questions.json`, plus 16 questions the handbook can't answer): the questions
as written were all answered on the first try (the second search never ran). The casual ones went
from 20/24 to 24/24 answered with the right passage, nothing got worse, and all 16 unanswerable
questions still got "couldn't find" (no made-up answers). The second try adds about 4.7 s (p90
5.7 s: rewrite 1 s, search 0.3 s, rerank 2.7 s on a busy CPU), paid only by questions the first
search couldn't answer. Multi-query on every question was not used: studies find its gain mostly
vanishes after reranking, while running it only when the first search fails keeps most of the
gain for a fraction of the cost.

**Background indexing.** An upload is stored as a job in Postgres (`voxrag_ingestion_jobs`,
with the file's bytes until it's processed) and the request returns at once. `INGEST_WORKERS`
(2) loops inside the service take the oldest queued job (`FOR UPDATE SKIP LOCKED`, so no job is
taken twice), run the ingestion graph and record `ready` with the result or `failed` with the
reason; the file's bytes are then dropped. A new upload wakes them; otherwise they look every
`INGEST_POLL_SECONDS`. If the service stops mid-way, unfinished jobs are queued again at the next
start, and a file interrupted `INGEST_MAX_ATTEMPTS` (3) times is marked failed. Recovery assumes
one RAG service instance.

**Checks and limits on uploads.** A file is checked before it's queued, and refused at once with
the reason: its content must match its extension (a `.pdf` really is a PDF that opens without a
password, a `.docx` a Word document, a `.txt` / `.md` text rather than binary), at most
`UPLOAD_MAX_MB` (25 MB), a PDF at most `UPLOAD_MAX_PAGES` (1000) pages, and a `.docx` (a zip
archive) may unpack to at most `UPLOAD_MAX_UNZIPPED_MB` (200 MB). Each user may keep
`MAX_DOCUMENTS_PER_USER` (200) documents, counting uploads still queued; a new version of a file
they already have doesn't need room, and an admin's shared documents don't count. Indexing one
file may take `INGEST_TIMEOUT_SECONDS` (600) before it fails.

**Rate limits** (per service instance, in memory; `429` with `Retry-After` when exceeded):
`RATE_QUESTIONS_PER_MINUTE` (20) per user across questions, voice, transcription and speech;
`RATE_UPLOADS_PER_HOUR` (100 files) per user; `RATE_LOGINS_PER_15_MINUTES` (10) failed sign-ins
per account (successful ones don't count; someone guessing can lock the owner out for the rest
of the window); `RATE_REGISTRATIONS_PER_HOUR` (20) per client address. Behind a reverse proxy
set `TRUST_FORWARDED_FOR=true` so the client's address is used rather than the proxy's.

**Whose documents.** Each document belongs to the user who uploaded it, or is **shared** (added
by an admin with `scope=shared`). A question searches only the asking user's own documents plus
the shared ones: the owner filter is applied inside Qdrant on both the embedding and the BM25
side, and a search with no user is refused rather than run unfiltered. `owner` is a Qdrant
tenant index, so filtered searches stay fast as users are added. Duplicate checks and "same name
replaces the old version" only look at the uploader's own documents, so two people can upload
the same file without seeing each other's. Passages stored before documents had owners are
marked shared at startup.

Each Qdrant point is one chunk. Its payload holds:
- **chunk:** `content`, `chunk_index`, `tokens`, `section` / `section_path` (when under a heading), `page_start`, `page_end` (PDF only)
- **document:** `document_id`, `owner` (the uploader's user id, or `shared`), `source`, `file_type`, `size_bytes`, `sha256`, `ingested_at`, plus what the file itself stores, when present: `title`, `author`, `subject`, `keywords`, `creator`, `producer`, `last_modified_by`, `created`, `modified`, `total_pages`

`document_id`, `source`, `sha256` and `chunk_index` are indexed, and every chunk records its `embedding_model`.

Re-uploads: a file whose content (`sha256`) is already stored is **skipped** without re-embedding. A file with the same name but new content **replaces** the old version, which is deleted only after the new one is fully stored. If storing fails midway, the partial document is removed.

## Accounts

Every endpoint except `/health` and `/auth/*` needs a signed-in user: send
`Authorization: Bearer <access_token>` from `/auth/register` or `/auth/login`.

- **Accounts** live in Postgres (`voxrag_users`): email (stored lower case, unique), an Argon2
  password hash (never the password) and a role, `user` or `admin`.
- **Tokens** are signed JWTs (HS256, `AUTH_SECRET`) holding only the user id and an expiry
  (`ACCESS_TOKEN_MINUTES`, default 12 hours). Every request loads the account, so a deleted
  account or a changed role takes effect at once.
- **Login** gives the same answer for a wrong password and an unknown email, in the same time.
- **The first admin** is made from the command line; the password is asked for, never passed as
  an argument:

  ```bash
  cd services/rag
  uv run python -m scripts.create_user you@example.com --admin            # new admin account
  uv run python -m scripts.create_user you@example.com --admin --promote  # existing account -> admin
  ```
- `ALLOW_REGISTRATION=false` closes `/auth/register`; accounts are then made with the script only.
- **Deleting an account** (`DELETE /auth/me` with the password) removes, in order: the user's
  upload jobs, their documents (every passage they own; shared documents stay), every
  conversation saved for them (found through the `user_id` in each checkpoint's metadata, so
  cancelled first questions that never reached the list go too) and their conversation list,
  then the account. If a step fails the account still exists and deleting again finishes it. A
  file being indexed at that moment is discarded by the worker once it finishes.
- **Logs hold no one's words:** no questions, transcripts, rewritten follow-ups or file names;
  only ids, sizes, counts and timings.

## Conversation memory

Each `/query` belongs to a conversation (`thread_id`). The query graph is compiled with LangGraph's Postgres checkpointer (`AsyncPostgresSaver`), which saves the conversation's questions and answers after each turn; it survives restarts.

- **Follow-ups are rewritten first.** The `understand` node turns a follow-up like "and during probation?" into a standalone question using the earlier turns (`gpt-4o-mini`, temperature 0; prompt in `app/core/prompts.py`). That question is what gets searched, reranked and answered, and the response returns it as `search_query`. The first turn of a conversation is used as is, with no extra LLM call.
- **What is saved:** only the questions and the model's answers (with citation markers, which keeps the model citing on later turns; `GET /conversations/{thread_id}` shows them without). Each answer also keeps the passages it was based on (with their `cited` flags), so a reopened conversation shows its sources; they are never sent back to the model. Passages are still retrieved fresh every turn.
- **What the LLM sees:** the most recent whole turns that fit in `HISTORY_MAX_TOKENS` (1500). The full conversation stays saved.
- **Listing conversations:** after each answered turn, a small entry (title = the first question, number of turns, times) is kept in a LangGraph Store in the same Postgres; `GET /conversations` lists them, most recently active first.
- A turn that fails saves nothing. `CHECKPOINT_DB_URL=memory` keeps conversations in process memory instead (lost on restart).
- **Whose conversation:** each conversation belongs to the user who started it. The client's `thread_id` is saved under the user (`<user id>:<thread_id>` in the checkpointer, `("conversations", <user id>)` in the store), so a user can only list, read, continue or delete their own; someone else's id is simply "not found", and two users using the same `thread_id` get two separate conversations.
- **Upgrading:** conversations saved before accounts existed have no owner and can't be reached any more; `uv run python -m scripts.delete_ownerless_conversations` (in `services/rag`) deletes them.

On the test handbook (`scripts/eval_conversation.py`, 8 conversations, 9 follow-ups): the right passage is in the top 3 for 9/9 follow-ups when rewritten, 7/9 with the raw follow-up text. Rewriting adds about 0.9 s to follow-ups.

## Speech-to-text

Spoken questions go to `/voice/query` (or `/voice/query/stream`) as a recorded file: flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav or webm, up to `TRANSCRIBE_MAX_MB` (10). The query graph's `transcribe` node turns it into text with OpenAI's transcription API, and from there it is handled exactly like a typed question: the transcript is saved as the user's message, follow-ups are rewritten, and typed and spoken turns can share a `thread_id`. Silence returns 422 "No speech detected", and nothing is saved.

- **Model:** `gpt-4o-mini-transcribe`, $0.003 per minute of audio (a 4-second question costs about $0.0002). OpenAI shuts it down on **26 Feb 2027**; then set `TRANSCRIBE_MODEL=gpt-transcribe` ($0.0045/min, same API, no code change).
- **Settings:** `TRANSCRIBE_LANGUAGE` (default `en`; empty = detect), `TRANSCRIBE_PROMPT` (optional words or names to expect).
- **Test result** (`scripts/eval_transcription.py`, the 24 test questions spoken by OpenAI text-to-speech): 0.5% word error rate, 23/24 transcribed word for word, and 24/24 still find the right page, the same as typed. About 0.7 s per question. These clips are clean studio voices; real microphones and accents will do worse.
- **Keeping the cost down (client side):** billing is per minute of audio, so trim silence and stop recording when the user stops talking; send webm/opus; cap the recording length.

## Text-to-speech

The `tts` service runs [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts) on CPU (no per-character cost). It has its own container because Pocket TTS sets PyTorch to one thread for its whole process, which would slow the reranker. Compose gives it 4 CPUs: generation and decoding run in parallel, and with 2 CPUs speech came out slower than real time (0.83×, so playback would stutter); with 4 it runs at about 1.5×.

- **Spoken answers while they are written.** With `speak`, the RAG service cuts the streamed answer into sentences: the first one is sent as soon as it is complete, so audio starts early, and later pieces are at least `TTS_MIN_CHARS` (60) long. Each piece is synthesized in order and sent as `audio` events: `{seq, sentence, text (first block of a sentence), pcm16_base64, sample_rate: 24000}`, 16-bit mono PCM blocks of about 200 ms, to play back to back.
- **Speech never breaks answering.** If the TTS service is down or fails, an `audio_error` event is sent and the text answer still completes; the RAG service doesn't depend on it to start.
- **Model:** the 100M-parameter English model, int8-quantized, 2 generation threads, voice `alba` (26 built-in voices: `GET :8001/voices`). Settings: `TTS_LANGUAGE`, `TTS_QUANTIZE`, `TTS_THREADS`, `TTS_VOICE`.
- **Measured on this machine** (`services/tts/scripts/eval_tts.py`, 15 real answers, laptop i7-1185G7): first audio after about 160 ms, about 1.9× real time, and 2.6% word errors when the speech is transcribed back (mostly "1 hour" heard as "one-hour"). The 18M model is faster but once turned "0 to 5 years" into "2 to 5", so it isn't the default. In a full spoken question → spoken answer run, speech started 0.6 s after the first answer word.
- **One generation at a time.** The model isn't thread-safe, so requests queue. When the client disconnects, generation stops.
- **Licences and consent:** Pocket TTS code is MIT; the weights are CC-BY-4.0 (credit Kyutai); each built-in voice has its own licence ([tts-voices](https://huggingface.co/kyutai/tts-voices)). The image uses the open weights without voice cloning. Cloning needs the gated weights (a Hugging Face token), and Kyutai's terms forbid cloning a voice without that person's explicit consent. `TTS_VOICES_DIR` takes `.safetensors` voices you are allowed to use.

## Previewing chunks

```bash
cd services/rag
uv run python -m scripts.preview_chunks ../../data/file.pdf ../../data/file.docx
```

This uses the same loader and splitter as the service, without embedding or storing anything. For each file it writes `output/<file>/`: `chunks.md` (readable), `chunks.jsonl` (exact payloads), `document_metadata.json` and `summary.md`. `--chunk-size`, `--chunk-overlap` and `--min-tokens` override the settings for a trial run.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service and Qdrant status |
| POST | `/auth/register` | `{email, password}` (8+ characters): creates a `user` account and returns `{access_token, token_type, expires_in, user}` |
| POST | `/auth/login` | `{email, password}`: same response; 401 if they don't match |
| GET | `/auth/me` | The signed-in account: id, email, role |
| DELETE | `/auth/me` | `{password}`: deletes your account and everything it owns (documents, conversations, uploads); returns what was deleted. Wrong password: 403 |
| POST | `/upload_document` | Multipart field `file` (one or more PDF, DOCX, TXT or MD files); `scope`: `mine` (default) or `shared` (admins only, else 403). Returns `202` at once: `{jobs: [...], rejected: [{filename, error}]}` (unsupported or empty files are rejected right away); the files are indexed in the background |
| GET | `/documents/jobs?limit=50` | Your uploads, newest first: `job_id`, `filename`, `size_bytes`, `shared`, `status` (`queued`, `processing`, `ready`, `failed`), `result` (when ready: `status` `created` / `replaced` / `skipped`, `document_id`, `chunks`, …), `error` (when failed), times |
| GET | `/documents/jobs/{job_id}` | One of your uploads (someone else's is 404) |
| POST | `/query` | `{"query": "...", "thread_id": "..."}` (`thread_id` optional: leave it out to start a conversation) returns `{thread_id, kind, search_query, widened, answer, cited, sources, model, usage, timings_ms}`; each source has `cited: true/false`. `kind`: `question` (answered from the documents), `social` / `off_topic` (a guardrail reply, no sources) or `not_found` (below `MIN_RERANK_SCORE` with the second-chance search off). `widened`: answered after the second-chance search (`timings_ms.widen` then says how long it took) |
| POST | `/query/stream` | Same input, plus optional `"speak": true`. Server-sent events: `sources`, then `token` events (citation markers removed), then `done` with `{cited, usage, thread_id, search_query, kind, widened}` (or `error`). A guardrail reply comes the same way, with `sources` empty. If the first answer is "couldn't find", it isn't sent: a `status` event `{stage: "widening", message}` comes instead, then a second `sources` event (replacing the first) and the second answer's `token`s. With `speak`, `audio` events arrive between the tokens and `audio_done` (or `audio_error`) before `done` (see Text-to-speech). The thread id is also in the `X-Thread-Id` header |
| GET | `/conversations?limit=50&offset=0` | Your conversations, most recently active first: `thread_id`, `title`, `turns`, `created_at`, `updated_at` |
| GET | `/conversations/{thread_id}` | The conversation's questions and answers, oldest first; each answer includes its `sources` |
| DELETE | `/conversations/{thread_id}` | Deletes one of your conversations (and its list entry) |
| POST | `/transcribe` | Multipart field `audio`: returns `{text, model, usage, timings_ms}` (speech-to-text only) |
| POST | `/voice/query` | Multipart `audio` + optional `thread_id`: a spoken question, answered like `/query`; the response adds `transcript` |
| POST | `/voice/query/stream` | Same input, plus form field `speak` (default `true`). Server-sent events: `transcript` first, then as `/query/stream` with the answer spoken |
| POST | `/speak` | `{"text": "..."}` returns the text as speech, a streamed WAV file |
| GET | `/documents` | Your documents and the shared ones, one entry each with `shared: true/false`; `?scope=mine` or `?scope=shared` for one kind |
| DELETE | `/documents/{document_id}` | Deletes one of your documents (all its chunks); shared ones need an admin (403). Someone else's document is 404 |
