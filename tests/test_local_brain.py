"""Tests for the Ollama fallback. No network and no live model are used."""

import config
from core.local_brain import LocalBrain, LocalBrainError


def test_default_settings_come_from_shared_config():
    brain = LocalBrain()

    assert brain.url == config.OLLAMA_URL
    assert brain.model == config.OLLAMA_MODEL
    assert brain.timeout_s == config.OLLAMA_TIMEOUT_S
    assert brain.keep_alive == config.OLLAMA_KEEP_ALIVE
    assert brain.temperature == config.OLLAMA_TEMPERATURE
    assert brain.num_predict == config.OLLAMA_NUM_PREDICT


def test_request_shape_and_reply_extraction():
    calls = []

    def transport(url, payload, timeout):
        calls.append((url, payload, timeout))
        return {"message": {"content": "  Hello there.  "}}

    brain = LocalBrain(
        model="gemma4:e4b",
        keep_alive="10m",
        num_predict=120,
        transport=transport,
    )
    reply = brain.ask(
        "what's up?",
        system_prompt="You are Cazmo.",
        history=[("hello", "hi"), ("how are you", "still here")],
    )

    assert reply == "Hello there."
    url, payload, timeout = calls[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert timeout == 90.0
    assert payload["model"] == "gemma4:e4b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["keep_alive"] == "10m"
    assert payload["options"]["num_predict"] == 120
    assert "temperature" not in payload
    assert payload["messages"] == [
        {"role": "system", "content": "You are Cazmo."},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "how are you"},
        {"role": "assistant", "content": "still here"},
        {"role": "user", "content": "what's up?"},
    ]


def test_think_field_is_retried_once_when_ollama_rejects_it():
    calls = []

    def transport(url, payload, timeout):
        calls.append((url, payload, timeout))
        if len(calls) == 1:
            raise LocalBrainError("Ollama HTTP 400: unknown field think")
        return {"message": {"content": "ok"}}

    brain = LocalBrain(transport=transport)
    assert brain.ask("hello", system_prompt="sys") == "ok"
    assert len(calls) == 2
    assert "think" not in calls[1][1]


def test_empty_reply_is_an_error():
    brain = LocalBrain(transport=lambda url, payload, timeout: {"message": {"content": "  "}})
    try:
        brain.ask("hello", system_prompt="sys")
    except LocalBrainError as exc:
        assert "no text" in str(exc)
    else:
        raise AssertionError("an empty local reply should fail")


def test_error_payload_is_an_error():
    brain = LocalBrain(
        transport=lambda url, payload, timeout: {"error": "model 'x' not found"}
    )
    try:
        brain.ask("hello", system_prompt="sys")
    except LocalBrainError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("an Ollama error payload should fail")


def test_empty_prompt_is_rejected_without_transport():
    brain = LocalBrain(transport=lambda *args: (_ for _ in ()).throw(AssertionError("no call")))
    try:
        brain.ask("  ", system_prompt="sys")
    except LocalBrainError as exc:
        assert "empty prompt" in str(exc)
    else:
        raise AssertionError("an empty prompt should fail")


def test_stream_request_shape_and_chunks():
    calls = []

    def stream_transport(url, payload, timeout):
        calls.append((url, payload, timeout))
        yield {"message": {"content": "Hel"}, "done": False}
        yield {"message": {"content": "lo"}, "done": True}

    brain = LocalBrain(
        model="gemma4:e4b",
        keep_alive="10m",
        num_predict=120,
        stream_transport=stream_transport,
    )
    chunks = list(
        brain.stream(
            "what's up?",
            system_prompt="You are Cazmo.",
            history=[("hello", "hi")],
        )
    )

    assert chunks == ["Hel", "lo"]
    url, payload, timeout = calls[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert timeout == 90.0
    assert payload["stream"] is True
    assert payload["think"] is False
    assert payload["messages"][-1] == {"role": "user", "content": "what's up?"}


def test_stream_retries_without_think_before_any_text():
    calls = []

    def stream_transport(url, payload, timeout):
        calls.append(payload)
        if len(calls) == 1:
            raise LocalBrainError("Ollama HTTP 400: unknown field think")
        yield {"message": {"content": "ok"}, "done": True}

    brain = LocalBrain(stream_transport=stream_transport)
    assert list(brain.stream("hello", system_prompt="sys")) == ["ok"]
    assert len(calls) == 2
    assert "think" not in calls[1]


def test_stream_without_text_is_an_error():
    def stream_transport(url, payload, timeout):
        yield {"done": True}

    brain = LocalBrain(stream_transport=stream_transport)
    try:
        list(brain.stream("hello", system_prompt="sys"))
    except LocalBrainError as exc:
        assert "no text" in str(exc)
    else:
        raise AssertionError("an empty local stream should fail")
