"""Offline validation of the Gradio presentation layer."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import (
    DemoController,
    benchmark_metrics,
    build_app,
    example_requests,
    format_events,
)


def test_frozen_benchmark_metrics():
    metrics = benchmark_metrics()

    assert metrics["paired"] == 39
    assert metrics["baseline"] == pytest.approx(20 / 39)
    assert metrics["final"] == pytest.approx(26 / 39)
    assert metrics["relative"] == pytest.approx(0.30)
    assert metrics["final_full"] == pytest.approx(0.65)


def test_preview_disables_inference():
    factory = Mock()

    controller = DemoController(
        live_enabled=False,
        session_factory=factory,
    )

    controller.submit("Check my order", [], "preview")

    factory.assert_not_called()
    assert controller.requests_used == 0


def test_controller_session_and_budget():
    session = Mock()

    session.send.return_value = SimpleNamespace(
        response="Order retrieved.",
        events=[
            {
                "type": "tool",
                "name": "get_order_details",
                "status": "success",
            }
        ],
        elapsed_seconds=1.2,
        reasoning_turns=2,
        tool_calls=1,
        tool_errors=0,
    )

    factory = Mock(return_value=session)

    controller = DemoController(
        live_enabled=True,
        session_factory=factory,
        max_requests=1,
    )

    result = controller.submit(
        "Check order", [], "test-session"
    )

    assert result[1][-1]["content"] == "Order retrieved."
    assert result[2][0][1] == "get_order_details"

    controller.submit(
        "Check another order", [], "test-session"
    )

    assert session.send.call_count == 1

    controller.reset("test-session")

    session.close.assert_called_once()
    assert not controller.sessions


def test_trace_does_not_expose_payload():
    rows = format_events([
        {
            "type": "tool",
            "name": "get_user_details",
            "status": "success",
            "content": "private raw payload",
        }
    ])

    assert "private raw payload" not in str(rows)


def test_example_generation():
    assert len(example_requests()) == 3


def test_gradio_build():
    application = build_app(live_enabled=False)

    assert application is not None
    assert application.get_config_file()["components"]


def test_access_code_rejection():
    factory = Mock()

    controller = DemoController(
        live_enabled=True,
        access_code="private-test-code",
        session_factory=factory,
    )

    result = controller.submit(
        "Check order", [], "test", "incorrect"
    )

    assert result[3] == "Access denied."
    assert controller.requests_used == 0
    factory.assert_not_called()


def test_public_live_mode_fails_closed(monkeypatch):
    from app import resolve_live_config

    monkeypatch.delenv("QUBRID_API_KEY", raising=False)

    assert not resolve_live_config(
        True, "0.0.0.0", "long-test-access-code"
    )

    monkeypatch.setenv(
        "QUBRID_API_KEY", "offline-placeholder"
    )

    assert not resolve_live_config(
        True, "0.0.0.0", ""
    )

    assert not resolve_live_config(
        True, "0.0.0.0", "short"
    )

    assert resolve_live_config(
        True, "0.0.0.0", "long-test-access-code"
    )
