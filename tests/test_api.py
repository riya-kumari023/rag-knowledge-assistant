import json
import shutil

import pytest
from conftest import DOCS
from fastapi.testclient import TestClient

from rag_assistant import __version__
from rag_assistant.api import create_app
from rag_assistant.config import Settings
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.llm import LLMError
from rag_assistant.service import KnowledgeBase, safe_filename

TOKEN = "s3cret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class EchoLLM:
    """Answers with the first passage's title, citing it."""

    name = "echo-model"

    def stream(self, messages):
        first = messages[1]["content"].split("\n")[2]  # "[1] Title"
        yield "From the documents: "
        yield f"{first[4:]} [1]."


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def make(llm=None, docs=DOCS, **overrides):
        options = {
            "index_dir": tmp_path / "index",
            "model_cache_dir": tmp_path / "models",
            "admin_token": TOKEN,
            "rate_limit_per_minute": 0,
            "global_rate_limit_per_minute": 0,
            "corpus_name": "test notes",
            "example_questions": ("What forms lightning?",),
        }
        options.update(overrides)
        settings = Settings(**options)
        kb = KnowledgeBase(settings, embedder=HashingEmbedder(), llm=llm or EchoLLM())
        if docs:
            kb.add_documents(docs)
        client = TestClient(create_app(settings, kb))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.strip().split("\n\n"):
        data = [line[5:].strip() for line in block.split("\n") if line.startswith("data:")]
        events.append(json.loads("\n".join(data)))
    return events


def test_health_info_and_home_page(make_client):
    client = make_client()
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 200

    info = client.get("/api/info").json()
    assert info["version"] == __version__
    assert info["corpus"] == "test notes"
    assert info["examples"] == ["What forms lightning?"]
    assert info["index"]["documents"] == 4
    assert info["answers"] == {"method": "llm", "model": "echo-model", "passages": 5}
    assert info["uploads_enabled"] is True

    home = client.get("/")
    assert home.status_code == 200
    assert "Knowledge Assistant" in home.text and f"v={__version__}" in home.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/theme.js").status_code == 200


def test_readyz_reports_an_empty_index(make_client):
    client = make_client(docs=[])
    response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["documents"] == 0


def test_search_returns_ranked_passages(make_client):
    body = (
        make_client().post("/api/search", json={"query": "doppler radar rainfall", "k": 2}).json()
    )
    assert body["results"][0]["doc_id"] == "radar"
    assert [r["rank"] for r in body["results"]] == [1, 2]


def test_ask_returns_a_cited_answer(make_client):
    body = make_client().post("/api/ask", json={"question": "How do field mills work?"}).json()
    assert body["method"] == "llm"
    assert body["answer"].endswith("[1].")
    assert body["citations"] == [1]
    assert body["sources"][0]["cited"] is True
    assert body["sources"][0]["doc_id"] == "sensors"


def test_ask_streams_server_sent_events(make_client):
    response = make_client().post(
        "/api/ask", json={"question": "thunderstorm lightning charge", "stream": True}
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [e["type"] for e in events] == ["sources", "token", "token", "done"]
    assert events[-1]["grounded"] is True


class CountingLLM(EchoLLM):
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def stream(self, messages):
        self.calls += 1
        if self.fail:
            raise LLMError("down", reason="it could not be reached")
        yield from super().stream(messages)


def test_a_repeated_question_is_answered_from_the_cache(make_client):
    llm = CountingLLM()
    client = make_client(llm=llm)
    first = client.post("/api/ask", json={"question": "How do field mills work?"}).json()
    again = client.post("/api/ask", json={"question": "how do field   mills work", "stream": True})
    events = parse_sse(again.text)
    assert llm.calls == 1
    assert first["cached"] is False
    assert [e["type"] for e in events] == ["sources", "token", "done"]
    done = events[-1]
    assert done["cached"] is True and done["question"] == "how do field   mills work"
    assert done["answer"] == first["answer"] and done["citations"] == first["citations"]
    assert events[1]["text"] == first["answer"]
    assert "rag_answer_cache_hits_total 1" in client.get("/metrics").text

    # Other search settings are a different question.
    client.post("/api/ask", json={"question": "How do field mills work?", "k": 2})
    assert llm.calls == 2


def test_changing_the_documents_empties_the_cache(make_client):
    llm = CountingLLM()
    client = make_client(llm=llm)
    client.post("/api/ask", json={"question": "How do field mills work?"})
    files = {"files": ("mills.md", b"# Mills\n\nField mills spin.", "text/markdown")}
    assert client.post("/api/documents", files=files, headers=AUTH).status_code == 201
    client.post("/api/ask", json={"question": "How do field mills work?"})
    assert llm.calls == 2


def test_fallback_answers_are_not_cached(make_client):
    llm = CountingLLM(fail=True)
    client = make_client(llm=llm)
    for _ in range(2):
        body = client.post("/api/ask", json={"question": "How do field mills work?"}).json()
        assert body["method"] == "extractive" and body["cached"] is False
    assert llm.calls == 2


def test_feedback_is_counted(make_client):
    client = make_client()
    vote = {"question": "How do field mills work?", "vote": "up", "method": "llm"}
    assert client.post("/api/feedback", json=vote).status_code == 204
    assert client.post("/api/feedback", json={**vote, "vote": "down"}).status_code == 204
    assert client.post("/api/feedback", json={**vote, "vote": "meh"}).status_code == 422
    metrics = client.get("/metrics").text
    assert 'rag_feedback_total{vote="up"} 1' in metrics
    assert 'rag_feedback_total{vote="down"} 1' in metrics


def test_extractive_answers_when_no_llm_is_configured(make_client, tmp_path):
    settings = Settings(index_dir=tmp_path / "plain", rate_limit_per_minute=0)
    kb = KnowledgeBase(settings, embedder=HashingEmbedder(), llm=None)
    kb.add_documents(DOCS)
    with TestClient(create_app(settings, kb)) as client:
        assert client.get("/api/info").json()["answers"]["method"] == "extractive"
        body = client.post("/api/ask", json={"question": "what do field mills measure"}).json()
        assert body["method"] == "extractive"
        assert body["citations"] == [1]
        assert client.post("/api/documents", files={"files": ("a.txt", b"x")}).status_code == 403


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "x" * 1001},
        {"question": "ok", "k": 50},
        {"question": "ok", "mode": "fuzzy"},
        {"question": "ok", "unknown": 1},
    ],
)
def test_bad_requests_are_rejected(make_client, payload):
    assert make_client().post("/api/ask", json=payload).status_code == 422


def test_rerank_is_refused_when_turned_off(make_client):
    response = make_client().post("/api/search", json={"query": "radar", "rerank": True})
    assert response.status_code == 400


def test_document_changes_need_the_admin_token(make_client):
    client = make_client()
    files = {"files": ("a.txt", b"Some text.", "text/plain")}
    assert client.post("/api/documents", files=files).status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.post("/api/documents", files=files, headers=wrong).status_code == 401
    assert client.delete("/api/documents/storms", headers=wrong).status_code == 401


def test_upload_search_and_delete_a_document(make_client):
    client = make_client()
    files = [
        (
            "files",
            ("Volcano notes.md", b"# Volcanoes\n\nMagma rises through vents.", "text/markdown"),
        ),
        ("files", ("table.csv", b"a,b", "text/csv")),
    ]
    response = client.post("/api/documents", files=files, headers=AUTH)
    assert response.status_code == 201
    body = response.json()
    assert body["added"] == [
        {
            "doc_id": "uploads/Volcano notes.md",
            "title": "Volcanoes",
            "source": "uploads/Volcano notes.md",
            "chunks": 1,
        }
    ]
    assert "only .txt, .md and .pdf" in body["errors"][0]

    hits = client.post("/api/search", json={"query": "magma vents", "k": 1}).json()["results"]
    assert hits[0]["doc_id"] == "uploads/Volcano notes.md"
    listing = client.get("/api/documents", params={"q": "volcano"}).json()
    assert listing["total"] == 1

    assert client.delete("/api/documents/uploads/Volcano notes.md", headers=AUTH).status_code == 200
    assert client.delete("/api/documents/uploads/Volcano notes.md", headers=AUTH).status_code == 404
    assert client.get("/api/info").json()["index"]["documents"] == 4
    hits = client.post("/api/search", json={"query": "magma vents", "mode": "bm25"}).json()
    assert hits["results"] == []


def test_uploading_only_bad_files_is_an_error(make_client):
    files = {"files": ("empty.txt", b"   ", "text/plain")}
    response = make_client().post("/api/documents", files=files, headers=AUTH)
    assert response.status_code == 400
    assert "no text found" in response.json()["detail"]["errors"][0]


def test_reupload_replaces_the_old_version(make_client):
    client = make_client()
    for text in (b"Old text about glaciers.", b"New text about deserts."):
        files = {"files": ("notes.txt", text, "text/plain")}
        assert client.post("/api/documents", files=files, headers=AUTH).status_code == 201
    hits = client.post("/api/search", json={"query": "glaciers", "mode": "bm25"}).json()
    assert hits["results"] == []
    assert client.get("/api/documents", params={"q": "notes"}).json()["total"] == 1


def test_rate_limit_answers_429_with_retry_after(make_client):
    client = make_client(rate_limit_per_minute=1)
    assert client.post("/api/search", json={"query": "radar"}).status_code == 200
    response = client.post("/api/search", json={"query": "radar"})
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) >= 1


def test_client_address_comes_from_the_trusted_proxy_hop(make_client):
    client = make_client(rate_limit_per_minute=1, proxy_hops=1)
    first = {"X-Forwarded-For": "1.1.1.1, 10.0.0.1"}
    second = {"X-Forwarded-For": "2.2.2.2, 10.0.0.2"}
    assert client.post("/api/search", json={"query": "a"}, headers=first).status_code == 200
    assert client.post("/api/search", json={"query": "a"}, headers=second).status_code == 200
    assert client.post("/api/search", json={"query": "a"}, headers=first).status_code == 429


def test_client_address_can_come_from_a_trusted_header(make_client):
    client = make_client(rate_limit_per_minute=1, client_ip_headers=("CF-Connecting-IP",))
    spoofed = {"X-Forwarded-For": "9.9.9.9"}
    first = {"CF-Connecting-IP": "1.1.1.1", **spoofed}
    second = {"CF-Connecting-IP": "2.2.2.2", **spoofed}
    assert client.post("/api/search", json={"query": "a"}, headers=first).status_code == 200
    assert client.post("/api/search", json={"query": "a"}, headers=second).status_code == 200
    assert client.post("/api/search", json={"query": "a"}, headers=first).status_code == 429


def test_oversized_bodies_are_refused(make_client):
    response = make_client().post(
        "/api/ask",
        content=b'{"question": "' + b"x" * 70_000 + b'"}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_security_headers_request_ids_and_metrics(make_client):
    client = make_client()
    response = client.get("/api/info", headers={"X-Request-ID": "abc123"})
    assert response.headers["x-request-id"] == "abc123"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "frame-ancestors 'self'" in response.headers["content-security-policy"]
    assert "content-security-policy" not in client.get("/docs").headers
    metrics = client.get("/metrics").text
    assert 'rag_http_requests_total{method="GET",route="/api/info",status="200"} 1' in metrics


def test_knowledge_base_reopens_and_rebuilds_a_missing_keyword_index(tmp_path):
    settings = Settings(index_dir=tmp_path / "index")
    kb = KnowledgeBase(settings, embedder=HashingEmbedder(), llm=None)
    kb.add_documents(DOCS)
    kb.close()
    shutil.rmtree(tmp_path / "index" / "bm25")

    reopened = KnowledgeBase(settings, embedder=HashingEmbedder(), llm=None)
    try:
        assert reopened.stats()["documents"] == 4
        hits = reopened.search("doppler radar", k=1, mode="bm25")
        assert hits[0].chunk.doc_id == "radar"
    finally:
        reopened.close()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\Report Q3.PDF", "Report Q3.pdf"),
        ("we$ird<name>.md", "we_ird_name_.md"),
        ("...", "document"),
    ],
)
def test_safe_filename(name, expected):
    assert safe_filename(name) == expected
