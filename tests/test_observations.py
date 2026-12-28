
import pytest

from agents.observations import ObservationStore


@pytest.fixture
def store():
    return ObservationStore()


def test_correlated_observation(store):
    store.register_call("C1", "calculate", {"expression": "2+2"})
    result = store.record_result("C1", "4")

    assert result.status == "observed"
    assert result.data == 4
    assert not store.pending


def test_unmatched_observation(store):
    with pytest.raises(ValueError):
        store.record_result("UNKNOWN", "4")


def test_duplicate_call(store):
    store.register_call("C1", "calculate", {})

    with pytest.raises(ValueError):
        store.register_call("C1", "calculate", {})


def test_duplicate_result(store):
    store.register_call("C1", "calculate", {})
    store.record_result("C1", "4")

    with pytest.raises(ValueError):
        store.record_result("C1", "4")


def test_explicit_error_flag(store):
    store.register_call("C1", "get_order_details", {})
    result = store.record_result("C1", "Not found", error=True)

    assert result.status == "failed"


def test_structured_error(store):
    store.register_call("C1", "get_order_details", {})
    result = store.record_result(
        "C1", '{"error": "Order not found"}'
    )

    assert result.status == "failed"


def test_text_error(store):
    store.register_call("C1", "get_order_details", {})
    result = store.record_result("C1", "Error: invalid order")

    assert result.status == "failed"


def test_empty_observation(store):
    store.register_call("C1", "get_order_details", {})
    result = store.record_result("C1", "")

    assert result.status == "unverified"


def test_order_tracking(store):
    store.register_call("C1", "get_order_details", {})
    store.record_result(
        "C1",
        '{"order_id": "ORDER-A", "status": "pending"}',
    )

    assert store.latest_entity(
        "order", "ORDER-A"
    )["status"] == "pending"


def test_latest_state(store):
    for call_id, status in [
        ("C1", "pending"),
        ("C2", "delivered"),
    ]:
        store.register_call(call_id, "get_order_details", {})
        store.record_result(
            call_id,
            {"order_id": "ORDER-A", "status": status},
        )

    assert store.latest_entity(
        "order", "ORDER-A"
    )["status"] == "delivered"


def test_entity_type_isolation(store):
    store.observe_entities({
        "order_id": "ORDER-A",
        "user_id": "USER-A",
    })

    assert store.latest_entity("user", "USER-A") is None


def test_mutation_requires_verification(store):
    store.register_call(
        "C1", "cancel_pending_order", {"order_id": "ORDER-A"}
    )

    result = store.record_result(
        "C1", {"order_id": "ORDER-A", "status": "cancelled"}
    )

    assert result.status == "unverified"
    assert not store.previously_succeeded(
        "cancel_pending_order", {"order_id": "ORDER-A"}
    )


def test_confirmed_mutation(store):
    arguments = {"order_id": "ORDER-A"}

    store.register_call("C1", "cancel_pending_order", arguments)
    store.record_result(
        "C1", {"order_id": "ORDER-A", "status": "cancelled"}
    )

    assert store.confirm_mutation("C1", verified=True)
    assert store.previously_succeeded(
        "cancel_pending_order", arguments
    )


def test_failed_mutation_cannot_be_confirmed(store):
    store.register_call("C1", "cancel_pending_order", {})
    store.record_result("C1", "Error: invalid status")

    assert not store.confirm_mutation("C1", verified=True)


def test_unverified_mutation_not_recorded(store):
    store.register_call("C1", "cancel_pending_order", {})
    store.record_result("C1", "Unknown outcome")

    assert not store.confirm_mutation("C1", verified=False)
    assert not store.successful_mutations


def test_argument_order_independence(store):
    assert store.signature("tool", {"a": 1, "b": 2}) == (
        store.signature("tool", {"b": 2, "a": 1})
    )


def test_changed_arguments_not_duplicate(store):
    assert store.signature("tool", {"a": 1}) != (
        store.signature("tool", {"a": 2})
    )


def test_session_isolation(store):
    store.observe_entities({"order_id": "ORDER-A"})

    assert ObservationStore().latest_entity(
        "order", "ORDER-A"
    ) is None
