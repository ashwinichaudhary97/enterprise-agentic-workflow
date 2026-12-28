"""Offline tests of the interactive E03 application adapter."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from demo.session import RetailSession
from tau2.domains.retail.data_model import get_db


@pytest.fixture(autouse=True)
def offline_configuration(monkeypatch):
    monkeypatch.setenv("QUBRID_API_KEY", "offline-test")
    monkeypatch.setenv(
        "QUBRID_BASE_URL",
        "http://127.0.0.1:9/v1",
    )
    monkeypatch.setenv(
        "QUBRID_MODEL",
        "openai/gpt-oss-120b",
    )

    def reject_network(*args, **kwargs):
        raise AssertionError("Live inference is forbidden in tests.")

    monkeypatch.setattr(
        ChatOpenAI,
        "_generate",
        reject_network,
    )


def reply(content="", tool_calls=None):
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 10,
            "total_tokens": 20,
        },
    )


def test_real_tool_execution():
    product_id = next(iter(get_db().products))

    with RetailSession() as session:
        model = Mock()

        model.invoke.side_effect = [
            reply(tool_calls=[{
                "id": "demo_product_read",
                "name": "get_product_details",
                "args": {"product_id": product_id},
                "type": "tool_call",
            }]),
            reply("Product details retrieved."),
        ]

        session.agent.bound_model = model

        result = session.send(
            "Please check this product."
        )

        assert result.response == "Product details retrieved."
        assert result.tool_calls == 1
        assert result.tool_errors == 0
        assert model.invoke.call_count == 2

        assert any(
            event.get("name") == "get_product_details"
            and event["status"] == "success"
            for event in result.events
        )

        messages = model.invoke.call_args.args[0]

        assert any(
            isinstance(message, ToolMessage)
            and message.tool_call_id == "demo_product_read"
            for message in messages
        )


def test_conversation_memory():
    with RetailSession() as session:
        model = Mock()

        model.invoke.side_effect = [
            reply("How can I help?"),
            reply("I can help with that."),
        ]

        session.agent.bound_model = model

        session.send("Hello")
        result = session.send("Check my order")

        assert result.reasoning_turns == 2

        messages = model.invoke.call_args.args[0]

        assert any(
            message.content == "Hello"
            for message in messages
        )


def test_session_isolation_and_cleanup():
    with RetailSession() as first, RetailSession() as second:
        assert first.session_id != second.session_id
        assert first.environment is not second.environment
        assert first.environment.tools is not second.environment.tools
        assert first.state is not second.state

        assert (
            first.agent.thread_id
            != second.agent.thread_id
        )

        directory = Path(first.directory.name)

        assert directory.exists()

    assert not directory.exists()


def test_interrupted_session_cannot_retry():
    with RetailSession() as session:
        model = Mock()
        model.invoke.side_effect = ConnectionError(
            "Simulated provider interruption"
        )

        session.agent.bound_model = model

        with pytest.raises(ConnectionError):
            session.send("Check my order")

        assert session.interrupted

        with pytest.raises(RuntimeError):
            session.send("Retry")

        assert model.invoke.call_count == 1


def test_input_validation():
    with RetailSession() as session:
        with pytest.raises(ValueError):
            session.send(" ")

        with pytest.raises(ValueError):
            session.send("x" * 4001)

        assert session.steps == 0


def test_execution_budget():
    with RetailSession(max_steps=1) as session:
        session.agent.bound_model = Mock()

        session.agent.bound_model.invoke.return_value = (
            reply("Hello.")
        )

        assert session.send("Hello").reasoning_turns == 1

        with pytest.raises(RuntimeError):
            session.send("One more request")


def test_closed_session():
    session = RetailSession()
    session.close()
    session.close()

    with pytest.raises(RuntimeError):
        session.send("Hello")
