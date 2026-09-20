"""Human actions on the shared browser must appear in the trace.

A measured YouTube run navigated to the video page with no successful tool call
between the failed click and the observation that found it there. The most
likely explanation was that a person clicked it in the browser panel - and it
could not be confirmed, because human input was invisible to the trace.

Human input mutates the same page the agent reasons about. A trace that cannot
show it cannot explain the run.
"""

from __future__ import annotations

import uuid

import pytest

from app.api.schemas import BrowserInputEvent
from app.api.tasks import _describe_input, _trace_human_input
from app.observability.trace import EventType


class RecordingRecorder:
    """Stands in for TraceRecorder; captures what would be persisted."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    async def restore(self) -> None:
        return None

    async def emit(self, event_type, **kwargs):
        self.events.append({"type": event_type, **kwargs})
        return None


def event(**kwargs) -> BrowserInputEvent:
    return BrowserInputEvent(**kwargs)


async def trace_one(**kwargs) -> dict | None:
    recorder = RecordingRecorder()
    await _trace_human_input(recorder, event(**kwargs))
    return recorder.events[0] if recorder.events else None


# ------------------------------------------------------- an event is emitted


@pytest.mark.asyncio
async def test_a_click_is_traced():
    emitted = await trace_one(type="click", x=120, y=240)

    assert emitted is not None, "the human click left no trace"
    assert emitted["type"] is EventType.HUMAN_INPUT
    assert "120" in emitted["message"] and "240" in emitted["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"type": "click", "x": 1, "y": 2}, "clicked"),
        ({"type": "dblclick", "x": 1, "y": 2}, "double-clicked"),
        ({"type": "wheel", "x": 1, "y": 2, "delta_y": 320}, "scrolled"),
        ({"type": "key", "key": "Enter"}, "Enter"),
        ({"type": "type", "text": "lofi"}, "4 character"),
    ],
)
async def test_every_acting_input_kind_is_described(kwargs, expected):
    emitted = await trace_one(**kwargs)
    assert emitted is not None
    assert expected in emitted["message"]


@pytest.mark.asyncio
async def test_a_key_chord_records_its_modifiers():
    emitted = await trace_one(type="key", key="a", modifiers=["Control"])
    assert "Control+a" in emitted["message"]
    assert emitted["data"]["key"] == "Control+a"


# ------------------------------------------- distinguishable from the agent


@pytest.mark.asyncio
async def test_human_input_is_distinguishable_from_agent_actions():
    """The point of the fix: afterwards you can tell who did what."""
    emitted = await trace_one(type="click", x=10, y=20)

    assert emitted["type"] is EventType.HUMAN_INPUT
    assert emitted["type"] is not EventType.TOOL_RESULT
    assert emitted["data"]["source"] == "human"
    assert emitted["node"] == "browser_panel"
    assert emitted["message"].startswith("Human ")


def test_the_event_type_is_not_hidden_by_the_ui():
    """The UI hides LOG rows, so LOG would have made this invisible."""
    hidden_in_ui = {"node_enter", "log", "tool_start", "policy_check"}
    assert EventType.HUMAN_INPUT.value not in hidden_in_ui


# ------------------------------------------------------------ what it leaks


@pytest.mark.asyncio
async def test_typed_text_is_never_recorded():
    """The shared browser holds live logged-in sessions."""
    secret = "hunter2-my-actual-password"
    emitted = await trace_one(type="type", text=secret)

    serialised = f"{emitted['message']} {emitted['data']}"
    assert secret not in serialised, "typed text reached the trace"
    assert "hunter" not in serialised
    assert emitted["data"]["text_length"] == len(secret)


def test_the_description_helper_keeps_no_text():
    message, data = _describe_input(event(type="type", text="sensitive"))
    assert "sensitive" not in message
    assert "text" not in data


@pytest.mark.asyncio
async def test_coordinates_are_recorded_since_they_are_not_sensitive():
    emitted = await trace_one(type="click", x=640, y=360)
    assert (emitted["data"]["x"], emitted["data"]["y"]) == (640, 360)


# ------------------------------------------------------------- what is not


@pytest.mark.asyncio
async def test_pointer_moves_are_not_traced():
    """One per mousemove would bury the run in noise."""
    recorder = RecordingRecorder()
    await _trace_human_input(recorder, event(type="move", x=1, y=2))
    assert recorder.events == []


@pytest.mark.asyncio
async def test_tracing_failure_never_breaks_the_input():
    """Observability is not allowed to cost the user their click."""

    class Broken(RecordingRecorder):
        async def emit(self, event_type, **kwargs):
            raise RuntimeError("database is down")

    await _trace_human_input(Broken(), event(type="click", x=1, y=2))


# ---------------------------------------------------------- through the API


def test_the_socket_traces_input_it_applies(settings, monkeypatch):
    """End to end over the real WS route, with a stub container."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api import tasks as tasks_module
    from app.api.tasks import router

    applied: list[str] = []
    recorder = RecordingRecorder()

    class StubSession:
        is_open = True

        async def start_screencast(self, sink):
            return None

        async def stop_screencast(self, sink=None):
            return None

        async def apply_input(self, kind, **kwargs):
            applied.append(kind)
            return {"applied": kind, "url": "https://example.com", "scroll_y": 0}

    async def fake_get(task_id, *, create=True):
        return StubSession()

    monkeypatch.setattr(tasks_module, "TraceRecorder", lambda *a, **kw: recorder)

    app = FastAPI()
    app.include_router(router)
    app.state.container = type(
        "C", (), {
            "browser": type("B", (), {"get": staticmethod(fake_get)})(),
            "settings": settings,
            "runner": type("R", (), {"keeps_browser_open": True})(),
            "session_factory": None,  # TraceRecorder is stubbed out below
        },
    )()

    client = TestClient(app)
    with client.websocket_connect(f"/tasks/{uuid.uuid4()}/browser/stream") as socket:
        socket.receive_json()  # ready
        socket.send_json({"type": "click", "x": 120, "y": 240})
        socket.send_json({"type": "move", "x": 5, "y": 5})
        socket.send_json({"type": "type", "text": "lofi"})

        deadline = 0
        while len(applied) < 3 and deadline < 300:
            import time as _time

            _time.sleep(0.01)
            deadline += 1

    kinds = [e["data"]["input"] for e in recorder.events]
    assert kinds == ["click", "type"], f"unexpected traced kinds: {kinds}"
    assert applied == ["click", "move", "type"], "tracing changed what was applied"
    assert all(e["type"] is EventType.HUMAN_INPUT for e in recorder.events)
