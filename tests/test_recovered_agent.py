from copy import deepcopy

import pytest

from langgraph.checkpoint.memory import InMemorySaver

from agents.recovered_agent import RecoveredAgent

from test_verified_agent import (
    USER,
    ORDER,
    PRODUCT,
    build_agent,
    call,
    say,
    user,
    observation,
)


@pytest.fixture
def build_recovered(build_agent):

    def build(responses):
        original, state = build_agent(responses)

        agent = object.__new__(RecoveredAgent)
        agent.__dict__.update(original.__dict__)

        agent.graph = agent._build_graph(InMemorySaver())

        return agent, state

    return build


def auth_call():
    return call(
        "find_user_id_by_email",
        {"email": USER["email"]},
        "auth",
    )


def test_missing_profile_retrieved_autonomously(build_recovered):

    agent, state = build_recovered([
        auth_call(),
        call(
            "get_order_details",
            {"order_id": ORDER["order_id"]},
            "proposed_order_read",
        ),
        say("Order retrieved."),
    ])

    _, state = agent.generate_next_message(
        user("Please retrieve my order_test."), state
    )

    response, state = agent.generate_next_message(
        observation("auth", USER["user_id"]), state
    )

    assert response.tool_calls[0].name == "get_user_details"
    assert response.raw_data["verification"]["prerequisite_reads"] == 1
    assert response.raw_data["verification"]["verification_rejections"] == 0

    profile_id = response.tool_calls[0].id

    response, state = agent.generate_next_message(
        observation(profile_id, USER), state
    )

    assert response.tool_calls[0].name == "get_order_details"
    assert response.raw_data["verification"]["autonomous_discovery_reads"] == 1
    assert response.raw_data["verification"]["inference_calls"] == 0
    assert response.usage["prompt_tokens"] == 0

    order_id = response.tool_calls[0].id

    response, state = agent.generate_next_message(
        observation(order_id, ORDER), state
    )

    assert response.content == "Order retrieved."
    assert agent.bound_model.invoke.call_count == 3


def test_two_orders_and_payment_refresh(build_recovered):

    profile = deepcopy(USER)
    profile["orders"] = ["order_test", "other_order"]

    first = {**deepcopy(ORDER), "status": "delivered"}

    second = {
        **deepcopy(first),
        "order_id": "other_order",
    }

    def exchange(order_id, identifier):
        return call(
            "exchange_delivered_order_items",
            {
                "order_id": order_id,
                "item_ids": ["item_old"],
                "new_item_ids": ["item_new"],
                "payment_method_id": "paypal_test",
            },
            identifier,
        )

    agent, state = build_recovered([
        auth_call(),
        call(
            "get_user_details",
            {"user_id": USER["user_id"]},
            "profile",
        ),
        call(
            "get_product_details",
            {"product_id": PRODUCT["product_id"]},
            "product",
        ),
        say("Please confirm both exchanges."),
        exchange("order_test", "first_exchange"),
        exchange("other_order", "deferred_exchange"),
        exchange("other_order", "second_exchange"),
        say("Both exchanges were requested."),
    ])

    _, state = agent.generate_next_message(
        user("Exchange both of my delivered orders."), state
    )

    _, state = agent.generate_next_message(
        observation("auth", USER["user_id"]), state
    )

    response, state = agent.generate_next_message(
        observation("profile", profile), state
    )

    assert response.tool_calls[0].arguments == {
        "order_id": "order_test"
    }

    response, state = agent.generate_next_message(
        observation(response.tool_calls[0].id, first), state
    )

    assert response.tool_calls[0].arguments == {
        "order_id": "other_order"
    }

    response, state = agent.generate_next_message(
        observation(response.tool_calls[0].id, second), state
    )

    assert response.tool_calls[0].name == "get_product_details"

    response, state = agent.generate_next_message(
        observation("product", PRODUCT), state
    )

    assert "confirm" in response.content

    response, state = agent.generate_next_message(
        user("Yes, proceed with both exchanges."), state
    )

    assert response.tool_calls[0].id == "first_exchange"

    first_changed = {
        **first,
        "status": "exchange requested",
        "exchange_items": ["item_old"],
        "exchange_new_items": ["item_new"],
        "exchange_payment_method_id": "paypal_test",
        "exchange_price_difference": 7.5,
    }

    response, state = agent.generate_next_message(
        observation("first_exchange", first_changed), state
    )

    assert response.tool_calls[0].name == "get_user_details"

    trace = response.raw_data["verification"]

    assert trace["verified_mutations"] == 1
    assert trace["prerequisite_reads"] == 1
    assert trace["verification_rejections"] == 0

    response, state = agent.generate_next_message(
        observation(response.tool_calls[0].id, profile),
        state,
    )

    assert response.tool_calls[0].id == "second_exchange"

    second_changed = {
        **first_changed,
        "order_id": "other_order",
    }

    response, state = agent.generate_next_message(
        observation("second_exchange", second_changed),
        state,
    )

    assert response.raw_data["verification"]["verified_mutations"] == 2
    assert response.raw_data["verification"]["uncertain_mutations"] == 0
    assert not response.tool_calls
    assert "deferred_exchange" not in str(state.messages)

    checkpoint = agent.graph.get_state(agent.graph_config)

    assert not checkpoint.values["recovery_events"]
