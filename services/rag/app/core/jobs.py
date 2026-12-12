"""Ingestion jobs: uploads waiting to be indexed, and what became of them.

An upload is stored as a job (the file's bytes, its owner, who uploaded it) and the request
returns at once; IngestionWorker (app/core/ingest_worker.py) indexes it in the background.

    queued -> processing -> ready   (result: created / replaced / skipped, as the ingestion graph says)
                         -> failed  (error: why)

The file's bytes are dropped as soon as the job ends. Jobs are claimed with
`FOR UPDATE SKIP LOCKED`, so several workers never take the same job. A job left "processing"
by a stopped service is queued again at startup (`recover`), up to `max_attempts` times; after
that it fails, so a file that crashes the service can't block indexing for ever.
Assumes one service instance (recovery requeues every "processing" job).
"""

import asyncio
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Literal, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

Status = Literal["queued", "processing", "ready", "failed"]
TABLE = "voxrag_ingestion_jobs"
INTERRUPTED = "Indexing was interrupted too many times (the file may be too large or damaged)"


@dataclass(frozen=True)
class Job:
    id: str
    owner: str  # whose document it becomes: a user id or "shared"
    uploaded_by: str  # the user who uploaded it (sees the job)
    filename: str
    size_bytes: int
    status: Status
    attempts: int
    created_at: datetime
    updated_at: datetime
    result: dict | None = None
    error: str | None = None
    data: bytes | None = field(default=None, repr=False)  # only while queued / processing

    def public(self) -> dict:
        return {
            "job_id": self.id,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "shared": self.owner == "shared",
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class JobQueue(Protocol):
    async def setup(self) -> None: ...
    async def enqueue(self, owner: str, uploaded_by: str, filename: str, data: bytes) -> Job: ...
    async def claim(self) -> Job | None: ...  # the oldest queued job, now "processing" (with data)
    async def complete(self, job_id: str, result: dict) -> bool: ...  # False: the job was deleted meanwhile
    async def fail(self, job_id: str, error: str) -> None: ...
    async def get(self, job_id: str, uploaded_by: str) -> Job | None: ...
    async def list(self, uploaded_by: str, limit: int = 50) -> list[Job]: ...
    async def recover(self, max_attempts: int) -> tuple[int, int]: ...  # (requeued, failed)
    async def delete_for_user(self, user_id: str) -> int: ...
    async def count_active(self, owner: str) -> int: ...  # queued or processing, for `owner`


_SCHEMA = """
CREATE TABLE IF NOT EXISTS {table} (
    id          uuid PRIMARY KEY,
    owner       text NOT NULL,
    uploaded_by text NOT NULL,
    filename    text NOT NULL,
    size_bytes  integer NOT NULL,
    data        bytea,
    status      text NOT NULL CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    attempts    integer NOT NULL DEFAULT 0,
    result      jsonb,
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS {table}_queued ON {table} (created_at) WHERE status = 'queued';
CREATE INDEX IF NOT EXISTS {table}_uploader ON {table} (uploaded_by, created_at DESC);
"""
_COLUMNS = "id, owner, uploaded_by, filename, size_bytes, status, attempts, result, error, created_at, updated_at"


def _job(row: dict) -> Job:
    return Job(id=str(row["id"]), owner=row["owner"], uploaded_by=row["uploaded_by"], filename=row["filename"],
               size_bytes=row["size_bytes"], status=row["status"], attempts=row["attempts"],
               created_at=row["created_at"], updated_at=row["updated_at"], result=row["result"],
               error=row["error"], data=row.get("data"))


def _uuid(value: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


class PostgresJobQueue:
    """Jobs in the `voxrag_ingestion_jobs` table (or `table`); the pool must use dict rows (see app.main)."""

    def __init__(self, pool: AsyncConnectionPool, table: str = TABLE):
        if not table.isidentifier():
            raise ValueError(f"Not a table name: {table!r}")
        self._pool = pool
        self._t = table

    async def setup(self) -> None:
        async with self._pool.connection() as conn:
            for statement in _SCHEMA.format(table=self._t).split(";"):
                if statement.strip():
                    await conn.execute(statement)

    async def enqueue(self, owner: str, uploaded_by: str, filename: str, data: bytes) -> Job:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"INSERT INTO {self._t} (id, owner, uploaded_by, filename, size_bytes, data, status) "
                f"VALUES (%s, %s, %s, %s, %s, %s, 'queued') RETURNING {_COLUMNS}",
                (uuid.uuid4(), owner, uploaded_by, filename, len(data), data),
            )
            return _job(await cur.fetchone())

    async def claim(self) -> Job | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"UPDATE {self._t} SET status = 'processing', attempts = attempts + 1, updated_at = now() "
                f"WHERE id = (SELECT id FROM {self._t} WHERE status = 'queued' "
                f"            ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1) "
                f"RETURNING {_COLUMNS}, data"
            )
            row = await cur.fetchone()
        return _job(row) if row else None

    async def complete(self, job_id: str, result: dict) -> bool:
        return await self._finish(job_id, "ready", Jsonb(result), None)

    async def fail(self, job_id: str, error: str) -> None:
        await self._finish(job_id, "failed", None, error)

    async def _finish(self, job_id: str, status: str, result, error: str | None) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"UPDATE {self._t} SET status = %s, result = %s, error = %s, data = NULL, "
                "updated_at = now() WHERE id = %s",
                (status, result, error, uuid.UUID(job_id)),
            )
            return cur.rowcount > 0

    async def get(self, job_id: str, uploaded_by: str) -> Job | None:
        if (jid := _uuid(job_id)) is None:
            return None
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_COLUMNS} FROM {self._t} WHERE id = %s AND uploaded_by = %s", (jid, uploaded_by)
            )
            row = await cur.fetchone()
        return _job(row) if row else None

    async def list(self, uploaded_by: str, limit: int = 50) -> list[Job]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_COLUMNS} FROM {self._t} WHERE uploaded_by = %s "
                f"ORDER BY created_at DESC LIMIT %s", (uploaded_by, limit)
            )
            return [_job(row) for row in await cur.fetchall()]

    async def recover(self, max_attempts: int) -> tuple[int, int]:
        async with self._pool.connection() as conn:
            failed = await conn.execute(
                f"UPDATE {self._t} SET status = 'failed', error = %s, data = NULL, updated_at = now() "
                "WHERE status = 'processing' AND attempts >= %s", (INTERRUPTED, max_attempts)
            )
            requeued = await conn.execute(
                f"UPDATE {self._t} SET status = 'queued', updated_at = now() WHERE status = 'processing'"
            )
            return requeued.rowcount, failed.rowcount

    async def count_active(self, owner: str) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT count(*) AS n FROM {self._t} WHERE owner = %s AND status IN ('queued', 'processing')",
                (owner,),
            )
            return (await cur.fetchone())["n"]

    async def delete_for_user(self, user_id: str) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"DELETE FROM {self._t} WHERE uploaded_by = %s OR owner = %s", (user_id, user_id)
            )
            return cur.rowcount


class InMemoryJobQueue:
    """Same behaviour in process memory (tests, CHECKPOINT_DB_URL=memory)."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = asyncio.Lock()

    async def setup(self) -> None:
        pass

    async def enqueue(self, owner: str, uploaded_by: str, filename: str, data: bytes) -> Job:
        now = datetime.now(timezone.utc)
        job = Job(id=str(uuid.uuid4()), owner=owner, uploaded_by=uploaded_by, filename=filename,
                  size_bytes=len(data), status="queued", attempts=0, created_at=now, updated_at=now, data=data)
        self._jobs[job.id] = job
        return self._public_copy(job)

    async def claim(self) -> Job | None:
        async with self._lock:
            queued = sorted((j for j in self._jobs.values() if j.status == "queued"), key=lambda j: j.created_at)
            if not queued:
                return None
            job = self._update(queued[0].id, status="processing", attempts=queued[0].attempts + 1)
            return job

    async def complete(self, job_id: str, result: dict) -> bool:
        if job_id not in self._jobs:
            return False
        self._update(job_id, status="ready", result=result, error=None, data=None)
        return True

    async def fail(self, job_id: str, error: str) -> None:
        if job_id in self._jobs:
            self._update(job_id, status="failed", result=None, error=error, data=None)

    async def get(self, job_id: str, uploaded_by: str) -> Job | None:
        job = self._jobs.get(job_id)
        return self._public_copy(job) if job and job.uploaded_by == uploaded_by else None

    async def list(self, uploaded_by: str, limit: int = 50) -> list[Job]:
        jobs = sorted((j for j in self._jobs.values() if j.uploaded_by == uploaded_by),
                      key=lambda j: j.created_at, reverse=True)
        return [self._public_copy(j) for j in jobs[:limit]]

    async def recover(self, max_attempts: int) -> tuple[int, int]:
        requeued = failed = 0
        for job in list(self._jobs.values()):
            if job.status != "processing":
                continue
            if job.attempts >= max_attempts:
                self._update(job.id, status="failed", error=INTERRUPTED, data=None)
                failed += 1
            else:
                self._update(job.id, status="queued")
                requeued += 1
        return requeued, failed

    async def count_active(self, owner: str) -> int:
        return sum(1 for j in self._jobs.values() if j.owner == owner and j.status in ("queued", "processing"))

    async def delete_for_user(self, user_id: str) -> int:
        doomed = [j.id for j in self._jobs.values() if user_id in (j.uploaded_by, j.owner)]
        for job_id in doomed:
            del self._jobs[job_id]
        return len(doomed)

    def _update(self, job_id: str, **changes) -> Job:
        job = replace(self._jobs[job_id], updated_at=datetime.now(timezone.utc), **changes)
        self._jobs[job_id] = job
        return job

    @staticmethod
    def _public_copy(job: Job) -> Job:
        return replace(job, data=None)
