import os
import time
import uuid
import pytest


def test_generate_question_mocked_returns_uuid_fast(monkeypatch):
    """Unit-ish: no network, deterministic, and fast."""
    # Ensure web_app import doesn't init camera/model
    monkeypatch.setenv("SKIP_INIT_SYSTEM", "1")

    # Import after env is set
    import web_app

    # Patch the internal OpenAI client call to avoid external network.
    # NOTE: web_app's Flask route handler is also named `generate_question`,
    # so we must NOT patch that function; instead patch the client call it makes.

    class _FakeMessage:
        def __init__(self, content: str):
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str):
            self.message = _FakeMessage(content)

    class _FakeCompletion:
        def __init__(self, content: str):
            self.choices = [_FakeChoice(content)]

    def _fake_create(*args, **kwargs):  # noqa: ANN001
        # Match the parser in web_app.generate_question (supports "问题："/"答案："/"难度：")
        return _FakeCompletion("问题：什么是进程调度？ 答案：操作系统决定哪个进程获得CPU。 难度：100")

    # Patch at the exact call site: client.chat.completions.create
    monkeypatch.setattr(web_app.client.chat.completions, "create", _fake_create)

    client = web_app.app.test_client()

    start = time.time()
    resp = client.post("/api/generate_question", json={"topic": "Operating System"})
    elapsed = time.time() - start

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert "question" in data and isinstance(data["question"], str) and data["question"].strip()
    assert "id" in data
    uuid.UUID(data["id"])  # validate UUID

    assert elapsed <= 1.0


@pytest.mark.skipif(
    os.environ.get("RUN_LLM_TESTS") != "1",
    reason="Set RUN_LLM_TESTS=1 to run integration test against Ark/OpenAI",
)
def test_generate_question_integration_returns_uuid_within_15s(monkeypatch):
    """Integration: hits the real LLM provider; may vary with network latency."""
    monkeypatch.setenv("SKIP_INIT_SYSTEM", "1")

    import web_app

    client = web_app.app.test_client()

    start = time.time()
    resp = client.post("/api/generate_question", json={"topic": "Operating System"})
    elapsed = time.time() - start

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert "question" in data and isinstance(data["question"], str) and data["question"].strip()
    assert "id" in data
    uuid.UUID(data["id"])  # validate UUID

    # Real network calls can easily exceed 5s; keep a reasonable bound.
    assert elapsed <= 15.0
