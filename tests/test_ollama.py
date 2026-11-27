"""Tests for the free local Ollama backend (no Ollama installation required)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import ollama
import pytest

from config.settings import load_settings
from modules.answer_verifier import VERIFICATION_SCHEMA, AnswerVerifier
from modules.ollama_client import OllamaClient, _ThinkFilter, strip_thinking
from modules.services import build_session_services, create_llm_client
from modules.claude_client import ClaudeClient
from utils.exceptions import ClaudeError, ProviderUnavailableError


class FakeOllama:
    """Mimics ``ollama.Client`` (chat + list). ``responder(params)`` returns text or raises."""

    def __init__(self, responder="Hello from a local model!", models=("llama3.2:3b",), done_reason="stop"):
        self.responder = responder if callable(responder) else (lambda _p, r=responder: r)
        self.models = models
        self.done_reason = done_reason
        self.calls: list[dict] = []

    def chat(self, **params):
        self.calls.append(params)
        text = self.responder(params)
        if isinstance(text, Exception):
            raise text
        if params.get("stream"):
            pieces = [text[i:i + 4] for i in range(0, len(text), 4)] or [""]
            chunks = [{"message": {"content": p}, "done": False} for p in pieces]
            chunks.append({"message": {"content": ""}, "done": True, "done_reason": self.done_reason})
            return iter(chunks)
        return {"model": params["model"], "message": {"role": "assistant", "content": text},
                "done": True, "done_reason": self.done_reason, "prompt_eval_count": 12, "eval_count": 7}

    def list(self):
        return {"models": [{"model": m} for m in self.models]}


@pytest.fixture
def ollama_settings(settings):
    settings.llm_provider = "ollama"
    settings.ollama_model = "llama3.2:3b"
    return settings


def test_provider_setting_selects_backend(settings, ollama_settings, tmp_path):
    assert isinstance(create_llm_client(ollama_settings), OllamaClient)
    ollama_settings.llm_provider = "claude"
    assert isinstance(create_llm_client(ollama_settings), ClaudeClient)
    s = load_settings(env_file=tmp_path / "none.env", llm_provider=" OLLAMA ")
    assert s.llm_provider == "ollama" and s.model_name == "llama3.2:3b"
    with pytest.raises(ValueError):
        load_settings(env_file=tmp_path / "none.env", llm_provider="gpt")


def test_complete_sends_system_prompt_and_options(ollama_settings):
    fake = FakeOllama("Paris is the capital of France.")
    client = OllamaClient(ollama_settings, client=fake)
    result = client.complete("Be brief.", [{"role": "user", "content": "Capital of France?"}], max_tokens=300)
    assert result.text == "Paris is the capital of France."
    assert result.input_tokens == 12 and result.output_tokens == 7
    call = fake.calls[0]
    assert call["model"] == "llama3.2:3b" and call["stream"] is False
    assert call["messages"][0] == {"role": "system", "content": "Be brief."}
    assert call["messages"][1] == {"role": "user", "content": "Capital of France?"}
    assert call["options"]["num_predict"] == 300 and call["options"]["num_ctx"] == 8192
    assert "format" not in call
    assert call["keep_alive"] == "30m"


def test_warm_up_loads_model_with_empty_chat(ollama_settings):
    fake = FakeOllama("")
    assert OllamaClient(ollama_settings, client=fake).warm_up()
    assert fake.calls[0]["messages"] == [] and fake.calls[0]["keep_alive"] == "30m"
    assert not OllamaClient(ollama_settings, client=FakeOllama(lambda _p: ConnectionError("down"))).warm_up()


def test_json_schema_uses_constrained_output(ollama_settings):
    payload = {"claims": [{"claim": "x", "status": "Supported", "evidence": ["S1"], "explanation": "y"}],
               "overall_status": "Supported"}
    fake = FakeOllama(json.dumps(payload))
    verifier = AnswerVerifier(OllamaClient(ollama_settings, client=fake), "{context}{answer}")
    result = verifier.verify("x [S1]", "[S1] ...")
    assert result.claims[0].status == "Supported"
    assert fake.calls[0]["format"] == VERIFICATION_SCHEMA
    assert fake.calls[0]["options"]["temperature"] == 0


def test_stream_yields_text_and_flags_truncation(ollama_settings):
    fake = FakeOllama("Machine learning lets computers learn from data.", done_reason="length")
    pieces = list(OllamaClient(ollama_settings, client=fake).stream("sys", [{"role": "user", "content": "q"}]))
    text = "".join(pieces)
    assert text.startswith("Machine learning lets computers learn from data.")
    assert "truncated" in text and len(pieces) > 3


def test_thinking_blocks_are_hidden():
    assert strip_thinking("<think>reasoning...</think>\nFinal answer.") == "Final answer."
    assert strip_thinking("Answer <think>unfinished") == "Answer"
    f = _ThinkFilter()
    stream = ["<th", "ink>secret ", "plan</thi", "nk>  Hello", " world <", "b>bold</b>"]
    out = "".join(f.feed(p) for p in stream) + f.flush()
    assert out == "Hello world <b>bold</b>"


def test_errors_are_friendly(ollama_settings):
    down = OllamaClient(ollama_settings, client=FakeOllama(lambda _p: ConnectionError("refused")))
    with pytest.raises(ProviderUnavailableError) as info:
        down.complete("s", [{"role": "user", "content": "q"}])
    assert "ollama.com/download" in info.value.user_message

    missing = OllamaClient(ollama_settings, client=FakeOllama(
        lambda _p: ollama.ResponseError("model 'llama3.2:3b' not found", 404)))
    with pytest.raises(ProviderUnavailableError) as info:
        list(missing.stream("s", [{"role": "user", "content": "q"}]))
    assert "ollama pull llama3.2:3b" in info.value.user_message

    other = OllamaClient(ollama_settings, client=FakeOllama(lambda _p: ollama.ResponseError("out of memory", 500)))
    with pytest.raises(ClaudeError) as info:
        other.complete("s", [{"role": "user", "content": "q"}])
    assert "out of memory" in info.value.user_message


def test_check_status(ollama_settings):
    ok, msg = OllamaClient(ollama_settings, client=FakeOllama(models=("llama3.2:3b",))).check_status()
    assert ok and "llama3.2:3b" in msg
    ok, msg = OllamaClient(ollama_settings, client=FakeOllama(models=("qwen2.5:7b",))).check_status()
    assert not ok and "ollama pull" in msg
    ollama_settings.ollama_model = "mistral"
    ok, _ = OllamaClient(ollama_settings, client=FakeOllama(models=("mistral:latest",))).check_status()
    assert ok


def test_general_chat_and_rag_work_with_ollama(ollama_settings, db, session_id, embedder, pdf_factory):
    def responder(params):
        if "format" in params:
            return json.dumps({"claims": [], "overall_status": "Supported"})
        if "rewrite" in params["messages"][0]["content"].lower():
            return "What was Acme's revenue in 2024?"
        return "Acme earned 120 million dollars [S1]."

    fake = FakeOllama(responder)
    svc = build_session_services(ollama_settings, db, session_id, embedder=embedder, ollama_client=fake)
    assert isinstance(svc.llm, OllamaClient)

    conv = svc.memory.new_conversation()
    svc.router.submit_user_message(conv.id, "Hi there", "general")
    assert svc.router.general_reply(conv.id).startswith("Acme earned")

    assert svc.documents.ingest("Acme.pdf", pdf_factory(["Acme revenue in 2024 was 120 million dollars."])).ok
    doc_conv = svc.memory.new_conversation("document")
    svc.router.submit_user_message(doc_conv.id, "What was Acme's revenue?", "document")
    result = svc.router.document_reply(doc_conv.id, "What was Acme's revenue?", svc.documents.list_documents())
    assert result.sources and result.sources[0].document_name == "Acme.pdf"
    assert result.verification is not None


# --- Real `ollama` package against a local stand-in server ----------------------------
class _StubOllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json({"models": [{"model": "llama3.2:3b", "name": "llama3.2:3b"}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] != "llama3.2:3b":
            return self._json({"error": f"model '{body['model']}' not found"}, 404)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for piece in ["Hello", " from", " stub"]:
                self.wfile.write((json.dumps({"model": body["model"], "message": {"role": "assistant",
                                  "content": piece}, "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({"model": body["model"], "message": {"role": "assistant", "content": ""},
                              "done": True, "done_reason": "stop"}) + "\n").encode())
        else:
            self._json({"model": body["model"], "message": {"role": "assistant", "content": "Non-streamed reply"},
                        "done": True, "done_reason": "stop", "prompt_eval_count": 3, "eval_count": 2})


@pytest.fixture
def stub_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubOllamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_real_ollama_package_against_stub_server(ollama_settings, stub_server):
    ollama_settings.ollama_base_url = stub_server
    client = OllamaClient(ollama_settings)  # uses the real ollama.Client
    assert client.check_status()[0]
    assert client.complete("s", [{"role": "user", "content": "q"}]).text == "Non-streamed reply"
    assert "".join(client.stream("s", [{"role": "user", "content": "q"}])) == "Hello from stub"

    ollama_settings.ollama_model = "missing-model"
    with pytest.raises(ProviderUnavailableError):
        OllamaClient(ollama_settings).complete("s", [{"role": "user", "content": "q"}])


def test_real_ollama_package_when_server_is_down(ollama_settings):
    ollama_settings.ollama_base_url = "http://127.0.0.1:9"  # nothing listens here
    client = OllamaClient(ollama_settings)
    ok, msg = client.check_status()
    assert not ok and "not running" in msg
    with pytest.raises(ProviderUnavailableError):
        client.complete("s", [{"role": "user", "content": "q"}])
