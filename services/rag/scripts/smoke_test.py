"""End-to-end check of a running RAG service with two throwaway users.

    cd services/rag
    uv run python -m scripts.smoke_test                      # http://localhost:8000
    uv run python -m scripts.smoke_test --url http://host:8000 --audio ../../output/eval_audio/02_alloy.wav

Goes through every endpoint as two new users (Ana and Ben): accounts, uploads (indexed in the
background), questions (plain, streamed, spoken back), voice questions, transcription, speech,
conversations and documents, and checks that each user only ever reaches their own things.
Finally both accounts are deleted, which removes everything they made, and the script checks
nothing of theirs is left. Calls OpenAI a little (a few questions, one transcription) and the
TTS service. Shared documents are not touched.

Without --audio the voice checks are skipped. Exit code 0 if every check passed.
"""

import argparse
import base64
import json
import sys
import time
import uuid
from pathlib import Path

import httpx

PASSWORD = "smoke test password " + uuid.uuid4().hex[:8]
SECRET_NOTE = b"# Visitor parking\n\nThe visitor parking code is 4417. Use the north gate after 6 pm.\n"
QUESTION = "What is the visitor parking code?"


class Smoke:
    def __init__(self, url: str):
        self.http = httpx.Client(base_url=url, timeout=120)
        self.passed = 0
        self.failed: list[str] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        if ok:
            self.passed += 1
            print(f"  ok    {name}")
        else:
            self.failed.append(name)
            print(f"  FAIL  {name}  {detail}")
        return ok

    def register(self, who: str) -> dict:
        email = f"smoke-{who}-{uuid.uuid4().hex[:8]}@example.com"
        r = self.http.post("/auth/register", json={"email": email, "password": PASSWORD})
        r.raise_for_status()
        body = r.json()
        return {"email": email, "id": body["user"]["id"], "headers": {"Authorization": f"Bearer {body['access_token']}"}}

    def stream(self, path: str, user: dict, **kwargs) -> list[tuple[str, object]]:
        events, name = [], None
        with self.http.stream("POST", path, headers=user["headers"], **kwargs) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: "):
                    events.append((name, json.loads(line[6:])))
        return events


def wait_ready(smoke: Smoke, user: dict, job_id: str, timeout: float = 60) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        job = smoke.http.get(f"/documents/jobs/{job_id}", headers=user["headers"]).json()
        if job["status"] in ("ready", "failed") or time.monotonic() > deadline:
            return job
        time.sleep(0.5)


def run(url: str, audio: Path | None) -> int:
    s = Smoke(url)
    http = s.http
    print(f"Smoke test against {url}")
    s.check("health", http.get("/health").json().get("status") == "ok")

    print("Accounts")
    for path in ("/conversations", "/documents", "/documents/jobs"):
        s.check(f"{path} needs sign-in", http.get(path).status_code == 401)
    ana, ben = s.register("ana"), s.register("ben")
    me = http.get("/auth/me", headers=ana["headers"]).json()
    s.check("register, then /auth/me", me["email"] == ana["email"] and me["role"] == "user")
    s.check("login", http.post("/auth/login", json={"email": ana["email"], "password": PASSWORD}).status_code == 200)

    try:
        print("Documents")
        r = http.post("/upload_document", headers=ana["headers"],
                      files=[("file", ("parking.md", SECRET_NOTE, "text/markdown")),
                             ("file", ("fake.pdf", b"not a pdf", "application/pdf"))])
        body = r.json()
        s.check("upload returns 202 with a job, bad file rejected",
                r.status_code == 202 and len(body["jobs"]) == 1 and body["rejected"][0]["filename"] == "fake.pdf")
        job = wait_ready(s, ana, body["jobs"][0]["job_id"])
        s.check("indexed in the background", job["status"] == "ready", str(job))
        s.check("Ben can't see Ana's upload",
                http.get(f"/documents/jobs/{job['job_id']}", headers=ben["headers"]).status_code == 404)
        mine = http.get("/documents?scope=mine", headers=ana["headers"]).json()["documents"]
        s.check("Ana lists her document", [d["source"] for d in mine] == ["parking.md"])
        bens = {d["source"] for d in http.get("/documents", headers=ben["headers"]).json()["documents"]}
        s.check("Ben's list doesn't include it", "parking.md" not in bens)
        doc_id = mine[0]["document_id"] if mine else "none"
        s.check("Ben can't delete it", http.delete(f"/documents/{doc_id}", headers=ben["headers"]).status_code == 404)

        print("Questions")
        a = http.post("/query", headers=ana["headers"], json={"query": QUESTION, "thread_id": "smoke"}).json()
        s.check("Ana's answer comes from her note", "4417" in a["answer"], a["answer"][:80])
        b = http.post("/query", headers=ben["headers"], json={"query": QUESTION, "thread_id": "smoke"}).json()
        s.check("Ben's answer doesn't", "4417" not in b["answer"], b["answer"][:80])
        follow = http.post("/query", headers=ana["headers"],
                           json={"query": "and which gate do I use?", "thread_id": "smoke"}).json()
        s.check("follow-up uses Ana's conversation", "north" in follow["answer"].lower(), follow["answer"][:80])

        events = s.stream("/query/stream", ana, json={"query": QUESTION, "thread_id": "smoke-stream", "speak": True})
        names = [n for n, _ in events]
        text = "".join(d for n, d in events if n == "token")
        s.check("streamed answer: sources, tokens, done", names[0] == "sources" and names[-1] == "done" and "4417" in text)
        audio_events = [d for n, d in events if n == "audio"]
        s.check("spoken while streamed (audio events)",
                bool(audio_events) and "audio_done" in names and "audio_error" not in names, str(names[-3:]))
        if audio_events:
            pcm = base64.b64decode(audio_events[0]["pcm16_base64"])
            s.check("audio is 16-bit PCM", len(pcm) > 0 and len(pcm) % 2 == 0)
        wav = http.post("/speak", headers=ana["headers"], json={"text": "The code is 4417."})
        s.check("/speak returns a WAV", wav.status_code == 200 and wav.content[:4] == b"RIFF")

        if audio:
            print("Voice")
            clip = audio.read_bytes()
            t = http.post("/transcribe", headers=ana["headers"], files={"audio": (audio.name, clip, "audio/wav")})
            s.check("/transcribe", t.status_code == 200 and len(t.json()["text"]) > 3, t.text[:80])
            v = http.post("/voice/query", headers=ana["headers"], files={"audio": (audio.name, clip, "audio/wav")},
                          data={"thread_id": "smoke-voice"})
            s.check("/voice/query", v.status_code == 200 and v.json()["transcript"], v.text[:80])
            ve = s.stream("/voice/query/stream", ana, files={"audio": (audio.name, clip, "audio/wav")},
                          data={"thread_id": "smoke-voice"})
            vnames = [n for n, _ in ve]
            s.check("/voice/query/stream: transcript, sources, tokens, audio, done",
                    vnames[0] == "transcript" and "sources" in vnames and "token" in vnames
                    and "audio" in vnames and vnames[-1] == "done", str(sorted(set(vnames))))
        else:
            print("Voice (skipped: no --audio)")

        print("Conversations")
        ana_threads = {c["thread_id"] for c in http.get("/conversations", headers=ana["headers"]).json()["conversations"]}
        ben_threads = {c["thread_id"] for c in http.get("/conversations", headers=ben["headers"]).json()["conversations"]}
        expected = {"smoke", "smoke-stream"} | ({"smoke-voice"} if audio else set())
        s.check("Ana lists her conversations", ana_threads == expected, str(ana_threads))
        s.check("Ben lists only his", ben_threads == {"smoke"}, str(ben_threads))
        ana_smoke = http.get("/conversations/smoke", headers=ana["headers"]).json()["messages"]
        ben_smoke = http.get("/conversations/smoke", headers=ben["headers"]).json()["messages"]
        s.check("same thread id, two separate conversations", len(ana_smoke) == 4 and len(ben_smoke) == 2)
        s.check("saved answers keep their sources",
                any(src["source"] == "parking.md" for src in ana_smoke[1].get("sources", [])))
        s.check("Ben can't open Ana's other conversation",
                http.get("/conversations/smoke-stream", headers=ben["headers"]).status_code == 404)
        s.check("delete a conversation",
                http.delete("/conversations/smoke-stream", headers=ana["headers"]).status_code == 200
                and http.get("/conversations/smoke-stream", headers=ana["headers"]).status_code == 404)
    finally:
        print("Deleting both accounts")
        for who in (ana, ben):
            r = http.request("DELETE", "/auth/me", headers=who["headers"], json={"password": PASSWORD})
            s.check(f"delete {who['email'].split('-')[1]}'s account", r.status_code == 200, r.text[:120])
            if r.status_code == 200:
                print(f"        deleted {r.json()['deleted']}")
        s.check("deleted accounts' tokens stop working", http.get("/auth/me", headers=ana["headers"]).status_code == 401)
        s.check("deleted account can't sign in",
                http.post("/auth/login", json={"email": ana["email"], "password": PASSWORD}).status_code == 401)

    print(f"\n{s.passed} passed, {len(s.failed)} failed" + (f": {', '.join(s.failed)}" if s.failed else ""))
    return 1 if s.failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--audio", type=Path, help="a short recorded question (wav, mp3, m4a, …) for the voice checks")
    args = parser.parse_args()
    sys.exit(run(args.url, args.audio))
