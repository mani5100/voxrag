"""Indexes queued uploads in the background, inside the service.

`workers` loops each take the oldest queued job, run the ingestion graph on it and record the
result (or the error). An upload wakes them at once (`notify`); otherwise they look for work
every `poll_seconds` (so jobs queued by another process are found too). Stopping cancels them;
an unfinished job is queued again at the next start (JobQueue.recover).

A file that takes longer than `timeout_seconds` fails. The ingestion graph stores nothing
half-way; a PDF parse already running in a worker thread can't be interrupted and finishes in
the background, which the page limit keeps bounded.
"""

import asyncio
import contextlib
import logging

from langgraph.graph.state import CompiledStateGraph

from app.core.jobs import Job, JobQueue
from app.core.vectorstore import HybridQdrantStore
from app.graphs.ingestion import ingestion_result

logger = logging.getLogger(__name__)


class IngestionWorker:
    def __init__(self, queue: JobQueue, graph: CompiledStateGraph, workers: int = 2,
                 poll_seconds: float = 2.0, max_attempts: int = 3, timeout_seconds: float = 600,
                 store: HybridQdrantStore | None = None):
        self._queue = queue
        self._graph = graph
        self._workers = workers
        self._poll = poll_seconds
        self._max_attempts = max_attempts
        self._timeout = timeout_seconds
        self._store = store  # to discard documents whose upload was deleted while indexing
        self._wake = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        requeued, failed = await self._queue.recover(self._max_attempts)
        if requeued or failed:
            logger.info("Ingestion jobs left unfinished: %d queued again, %d failed", requeued, failed)
        self._tasks = [asyncio.create_task(self._loop(i), name=f"ingest-{i}") for i in range(self._workers)]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks = []

    def notify(self) -> None:
        """New jobs were queued: look now instead of at the next poll."""
        self._wake.set()

    async def run_once(self) -> bool:
        """Process one queued job, if there is one. True if a job was processed."""
        job = await self._queue.claim()
        if job is None:
            return False
        await self._process(job)
        return True

    async def _loop(self, number: int) -> None:
        while True:
            try:
                if await self.run_once():
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:  # e.g. the database is briefly unreachable: keep the worker alive
                logger.exception("Ingestion worker %d: could not take a job", number)
            self._wake.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), self._poll)

    async def _process(self, job: Job) -> None:
        try:
            state = await asyncio.wait_for(
                self._graph.ainvoke({"filename": job.filename, "data": job.data, "owner": job.owner}), self._timeout
            )
            result = ingestion_result(state)
        except TimeoutError:
            logger.warning("Ingestion job %s took longer than %.0f s", job.id, self._timeout)
            await self._queue.fail(job.id, f"Indexing took longer than {self._timeout / 60:g} minutes, so it was "
                                           "stopped. Try splitting the file into smaller ones")
            return
        except Exception as e:
            logger.exception("Ingestion job %s failed", job.id)
            await self._queue.fail(job.id, str(e) or type(e).__name__)
            return
        if not await self._queue.complete(job.id, result):
            # The job was deleted while it ran (its account was deleted): don't keep what it stored.
            if self._store is not None and result["status"] != "skipped":
                await self._store.delete_document(result["document_id"], job.owner)
            logger.info("Ingestion job %s was deleted while indexing; its document was discarded", job.id)
            return
        logger.info("Ingestion job %s: %s", job.id, result["status"])
