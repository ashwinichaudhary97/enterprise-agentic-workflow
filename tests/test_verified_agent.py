import json
import sqlite3
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from tau2.data_model.message import (
    SystemMessage,
    UserMessage,
    ToolMessage,
)

from agents.baseline import to_langchain_message
from agents.tool_validation import ToolArgumentValidator
from agents.policy_verification import BusinessPolicyVerifier
from agents.verified_agent import (
    VerifiedAgent,
    reconstruct,
    verify_postcondition,
    replacement_difference,
)


ADDRESS = {
    "address1": "10 Test Street",
    "address2": "",
    "city": "Test City",
    "state": "CA",
    "country": "USA",
    "zip": "90001",
}

USER = {
    "user_id": "test_user",
    "name": {
        "first_name": "Test",
        "last_name": "User",
    },
    "address": ADDRESS,
    "email": "test@example.com",
    "payment_methods": {
        "gift_card_test": {
            "source": "gift_card",
            "id": "gift_card_test",
            "balance": 20.0,
        },
        "paypal_test": {
            "source": "paypal",
            "id": "paypal_test",
        },
    },
    "orders": ["order_test"],
}

PRODUCT = {
    "name": "Test Product",
    "product_id": "product_test",
    "variants": {
        "item_old": {
            "item_id": "item_old",
            "available": True,
            "price": 10.0,
            "options": {"color": "black"},
        },
        "item_new": {
            "item_id": "item_new",
            "available": True,
            "price": 17.5,
            "options": {"color": "blue"},
        },
        "item_unavailable": {
            "item_id": "item_unavailable",
            "available": False,
            "price": 15.0,
            "options": {"color": "red"},
        },
        "item_expensive": {
            "item_id": "item_expensive",
            "available": True,
            "price": 100.0,
            "options": {"color": "green"},
        },
    },
}

ORDER = {
    "order_id": "order_test",
    "user_id": "test_user",
    "address": ADDRESS,
    "items": [{
        "name": "Test Product",
        "product_id": "product_test",
        "item_id": "item_old",
        "price": 10.0,
        "options": {"color": "black"},
    }],
    "status": "pending",
    "fulfillments": [],
    "payment_history": [{
        "transaction_type": "payment",
        "amount": 10.0,
        "payment_method_id": "paypal_test",
    }],
    "cancel_reason": None,
    "exchange_items": None,
    "exchange_new_items": None,
    "exchange_payment_method_id": None,
    "exchange_price_difference": None,
    "return_items": None,
    "return_payment_method_id": None,
}

USAGE = {
    "input_tokens": 10,
    "output_tokens": 5,
    "total_tokens": 15,
}


def schema(name, fields):
    properties = {}

    for field in fields:
        properties[field] = (
            {"type": "array", "items": {"type": "string"}}
            if field in {"item_ids", "new_item_ids"}
            else {"type": "string"}
        )

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": name,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": fields,
                "additionalProperties": False,
            },
        },
    }


SCHEMAS = [
    schema("find_user_id_by_email", ["email"]),
    schema("get_user_details", ["user_id"]),
    schema("get_order_details", ["order_id"]),
    schema("get_product_details", ["product_id"]),
    schema("cancel_pending_order", ["order_id", "reason"]),
    schema(
        "modify_pending_order_items",
        ["order_id", "item_ids", "new_item_ids", "payment_method_id"],
    ),
    schema(
        "exchange_delivered_order_items",
        ["order_id", "item_ids", "new_item_ids", "payment_method_id"],
    ),
    schema(
        "return_delivered_order_items",
        ["order_id", "item_ids", "payment_method_id"],
    ),
]


def call(name, args, identifier):
    return AIMessage(
        content="",
        tool_calls=[{
            "name": name,
            "args": args,
            "id": identifier,
            "type": "tool_call",
        }],
        usage_metadata=USAGE,
    )


def say(content):
    return AIMessage(content=content, usage_metadata=USAGE)


def user(content):
    return UserMessage(role="user", content=content)


def observation(identifier, data):
    return ToolMessage(
        role="tool",
        id=identifier,
        requestor="assistant",
        content=json.dumps(data),
        error=False,
    )


def evidence_messages(state):
    return [
        to_langchain_message(message)
        for message in state.system_messages + state.messages
    ]


def initial_responses():
    return [
        call(
            "find_user_id_by_email",
            {"email": USER["email"]},
            "auth",
        ),
        call(
            "get_user_details",
            {"user_id": USER["user_id"]},
            "profile",
        ),
        call(
            "get_order_details",
            {"order_id": ORDER["order_id"]},
            "order",
        ),
        say("Please confirm the cancellation."),
    ]


@pytest.fixture
def build_agent(tmp_path):
    connections = []

    def build(responses):
        agent = object.__new__(VerifiedAgent)

        agent.llm_args = {}
        agent.turn_count = 0
        agent.tool_call_count = 0
        agent.tool_error_count = 0

        agent.argument_validator = ToolArgumentValidator(SCHEMAS)
        agent.policy_verifier = BusinessPolicyVerifier()

        agent.planner = Mock()
        agent.planner.last_usage = USAGE
        agent.planner.update.side_effect = ValueError(
            "Planner returned no valid plan"
        )

        agent.bound_model = Mock()
        agent.bound_model.invoke.side_effect = responses

        database = tmp_path / f"test_{len(connections)}.sqlite"
        connection = sqlite3.connect(
            str(database), check_same_thread=False
        )

        connections.append(connection)

        agent.graph = agent._build_graph(
            SqliteSaver(connection)
        )

        agent.graph_config = {
            "configurable": {"thread_id": "integration-test"}
        }

        state = SimpleNamespace(
            system_messages=[
                SystemMessage(
                    role="system",
                    content="Follow retail policy and verify actions.",
                )
            ],
            messages=[],
        )

        return agent, state

    yield build

    for connection in connections:
        connection.close()


def run_initial(agent, state):
    response, state = agent.generate_next_message(
        user("Cancel my order. My email is test@example.com."),
        state,
    )

    assert response.tool_calls[0].name == "find_user_id_by_email"

    response, state = agent.generate_next_message(
        observation("auth", USER["user_id"]), state
    )

    assert response.tool_calls[0].name == "get_user_details"

    response, state = agent.generate_next_message(
        observation("profile", USER), state
    )

    assert response.tool_calls[0].name == "get_order_details"

    response, state = agent.generate_next_message(
        observation("order", ORDER), state
    )

    assert "confirm" in response.content.lower()
    assert not response.tool_calls

    return state


def cancellation_call(identifier="cancel"):
    return call(
        "cancel_pending_order",
        {
            "order_id": ORDER["order_id"],
            "reason": "no longer needed",
        },
        identifier,
    )


def cancelled_order():
    data = deepcopy(ORDER)
    data["status"] = "cancelled"
    data["cancel_reason"] = "no longer needed"
    return data


def test_complete_mutation_and_checkpoint(build_agent):
    agent, state = build_agent(
        initial_responses()
        + [cancellation_call(), say("Your order was cancelled.")]
    )

    state = run_initial(agent, state)

    response, state = agent.generate_next_message(
        user("Yes, please cancel it."), state
    )

    assert response.tool_calls[0].name == "cancel_pending_order"

    response, state = agent.generate_next_message(
        observation("cancel", cancelled_order()), state
    )

    trace = response.raw_data["verification"]

    assert trace["verified_mutations"] == 1
    assert trace["uncertain_mutations"] == 0
    assert trace["usage_complete"]
    assert agent.tool_call_count == 4

    checkpoint = agent.graph.get_state(agent.graph_config)

    assert checkpoint.values["trace"]["verified_mutations"] == 1
    assert not checkpoint.values["pending_tool_calls"]
    assert agent.planner.update.call_count == 0


def test_invalid_arguments_repaired_before_dispatch(build_agent):
    agent, state = build_agent(
        initial_responses()
        + [
            call(
                "cancel_pending_order",
                {"order_id": ORDER["order_id"]},
                "invalid_cancel",
            ),
            cancellation_call(),
        ]
    )

    state = run_initial(agent, state)

    response, state = agent.generate_next_message(
        user("Yes, please cancel it."), state
    )

    assert response.tool_calls[0].id == "cancel"
    assert "reason" in response.tool_calls[0].arguments

    trace = response.raw_data["verification"]

    assert trace["verification_rejections"] == 1
    assert trace["inference_calls"] == 2
    assert response.usage["prompt_tokens"] == 20
    assert response.usage["completion_tokens"] == 10

    assert "invalid_cancel" not in str(state.messages)
    assert agent.tool_call_count == 4


def test_uncertain_mutation_cannot_be_replayed(build_agent):
    agent, state = build_agent(
        initial_responses()
        + [
            cancellation_call(),
            cancellation_call("duplicate_cancel"),
            say("The cancellation outcome requires reconciliation."),
        ]
    )

    state = run_initial(agent, state)

    _, state = agent.generate_next_message(
        user("Yes, please cancel it."), state
    )

    response, state = agent.generate_next_message(
        observation("cancel", ORDER), state
    )

    trace = response.raw_data["verification"]

    assert not response.tool_calls
    assert trace["verified_mutations"] == 0
    assert trace["uncertain_mutations"] == 1
    assert trace["verification_rejections"] >= 1
    assert agent.tool_call_count == 4
    assert "duplicate_cancel" not in str(state.messages)


def test_duplicate_successful_mutation_blocked(build_agent):
    agent, state = build_agent(
        initial_responses()
        + [cancellation_call(), say("Cancelled.")]
    )

    state = run_initial(agent, state)

    _, state = agent.generate_next_message(
        user("Yes."), state
    )

    _, state = agent.generate_next_message(
        observation("cancel", cancelled_order()), state
    )

    evidence = reconstruct(evidence_messages(state))

    proposed = cancellation_call("duplicate").tool_calls[0]

    assert agent._validate_action(proposed, evidence)


def test_replacement_checks(build_agent):
    agent, state = build_agent(initial_responses())
    state = run_initial(agent, state)

    evidence = reconstruct(evidence_messages(state))
    evidence["entities"]["product"]["product_test"] = PRODUCT

    args = {
        "order_id": "order_test",
        "item_ids": ["item_old"],
        "new_item_ids": ["item_new"],
        "payment_method_id": "gift_card_test",
    }

    proposed = {
        "name": "modify_pending_order_items",
        "args": args,
        "id": "replacement",
    }

    assert not agent._validate_action(proposed, evidence)

    for invalid in (
        "item_unavailable",
        "item_expensive",
        "unknown_item",
    ):
        bad = deepcopy(proposed)
        bad["args"]["new_item_ids"] = [invalid]

        assert agent._validate_action(bad, evidence)

    bad = deepcopy(proposed)
    bad["args"]["item_ids"] = ["item_old", "item_old"]
    bad["args"]["new_item_ids"] = ["item_new", "item_new"]

    assert agent._validate_action(bad, evidence)


def test_ownership_protection(build_agent):
    agent, state = build_agent(initial_responses())
    state = run_initial(agent, state)

    evidence = reconstruct(evidence_messages(state))

    proposed = {
        "name": "get_order_details",
        "args": {"order_id": "another_users_order"},
        "id": "other",
    }

    assert agent._validate_action(proposed, evidence)


def test_recovery_is_bounded(build_agent):
    bad = [
        call(
            "cancel_pending_order",
            {"order_id": "unknown_order"},
            f"invalid_{i}",
        )
        for i in range(4)
    ]

    agent, state = build_agent(bad)

    response, state = agent.generate_next_message(
        user("Cancel my order."), state
    )

    assert not response.tool_calls
    assert agent.tool_call_count == 0
    assert agent.bound_model.invoke.call_count <= 3


def test_event_driven_planner_fallback(build_agent):
    agent, state = build_agent([
        call(
            "find_user_id_by_email",
            {"email": USER["email"]},
            "auth",
        ),
        say("Authenticated."),
    ])

    response, state = agent.generate_next_message(
        user("Please check both my orders."), state
    )

    assert response.raw_data["verification"]["planner_called"]
    assert response.raw_data["verification"]["planner_fallback"]

    response, state = agent.generate_next_message(
        observation("auth", USER["user_id"]), state
    )

    assert not response.raw_data["verification"]["planner_called"]
    assert agent.planner.update.call_count == 1


def test_address_and_cancellation_postconditions():
    args = {
        "order_id": ORDER["order_id"],
        "reason": "no longer needed",
    }

    assert verify_postcondition(
        "cancel_pending_order",
        args,
        ORDER,
        cancelled_order(),
        {},
    )

    assert not verify_postcondition(
        "cancel_pending_order", args, ORDER, ORDER, {}
    )

    new_address = {**ADDRESS, "city": "Another City"}
    changed = {**ORDER, "address": new_address}

    assert verify_postcondition(
        "modify_pending_order_address",
        {"order_id": ORDER["order_id"], **new_address},
        ORDER,
        changed,
        {},
    )

    assert verify_postcondition(
        "modify_user_address",
        {"user_id": USER["user_id"], **new_address},
        USER,
        {**USER, "address": new_address},
        {},
    )


def test_return_exchange_and_item_postconditions():
    products = {"product_test": PRODUCT}

    delivered = {**ORDER, "status": "delivered"}

    args = {
        "order_id": ORDER["order_id"],
        "item_ids": ["item_old"],
        "payment_method_id": "paypal_test",
    }

    returned = {
        **delivered,
        "status": "return requested",
        "return_items": ["item_old"],
        "return_payment_method_id": "paypal_test",
    }

    assert verify_postcondition(
        "return_delivered_order_items",
        args,
        delivered,
        returned,
        products,
    )

    args["new_item_ids"] = ["item_new"]

    assert str(
        replacement_difference(ORDER, products, args)
    ) == "7.50"

    exchanged = {
        **delivered,
        "status": "exchange requested",
        "exchange_items": ["item_old"],
        "exchange_new_items": ["item_new"],
        "exchange_payment_method_id": "paypal_test",
        "exchange_price_difference": 7.5,
    }

    assert verify_postcondition(
        "exchange_delivered_order_items",
        args,
        delivered,
        exchanged,
        products,
    )

    assert not verify_postcondition(
        "exchange_delivered_order_items",
        args,
        delivered,
        {**exchanged, "exchange_price_difference": 100.0},
        products,
    )

    modified = {
        **ORDER,
        "status": "pending (item modified)",
        "items": [{
            **ORDER["items"][0],
            "item_id": "item_new",
            "price": 17.5,
            "options": {"color": "blue"},
        }],
    }

    assert verify_postcondition(
        "modify_pending_order_items",
        args,
        ORDER,
        modified,
        products,
    )


def test_payment_postcondition():
    changed = deepcopy(ORDER)

    changed["payment_history"].extend([
        {
            "transaction_type": "refund",
            "payment_method_id": "paypal_test",
            "amount": 10.0,
        },
        {
            "transaction_type": "payment",
            "payment_method_id": "gift_card_test",
            "amount": 10.0,
        },
    ])

    assert verify_postcondition(
        "modify_pending_order_payment",
        {
            "order_id": ORDER["order_id"],
            "payment_method_id": "gift_card_test",
        },
        ORDER,
        changed,
        {},
    )
